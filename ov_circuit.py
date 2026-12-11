"""Head 6.3's OV circuit: the fixed weights that turn "what's at the country position" into capital scores.

Head h in block 6 writes  head_out = W_O @ sum_pos a[pos] * (W_V @ x[pos] + b_V)
  W_V (32, 128), b_V (32,), W_O (128, 32)   FIXED weights
  x[pos] = block 6's input LayerNorm output at each position, a = attention from the last token   PROMPT-DEPENDENT
Head 6.3 puts ~all attention on the country, so head_out ~= OV @ x_country (+ W_O b_V),  OV = W_O @ W_V (128, 128).

It is the last block, so its effect on the logits is direct. Final LN is LN(r) = gamma * center(r) / sigma + beta,
with sigma fixed by the whole residual r. Holding sigma at its real value, the head's exact logit contribution is
  G @ center(head_out) / sigma,   G = W_U diag(gamma)   ("direct logit attribution")."""
import itertools
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REVISION = "EleutherAI/pythia-14m", "main"
TEMPLATES = {"flew-to": "I flew to {} and landed in", "capital": "The capital of {} is"}
PAIRS = [("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"),
         ("Japan", "Tokyo"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("England", "London"),
         ("Greece", "Athens"), ("Ireland", "Dublin"), ("Austria", "Vienna"), ("Poland", "Warsaw"),
         ("Portugal", "Lisbon"), ("China", "Beijing"), ("Sweden", "Stockholm")]
BLOCK, HEAD = 6, 3

tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, clean_up_tokenization_spaces=False)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.float32, use_safetensors=True, attn_implementation="eager"
).eval()
V, gn = len(tok), model.gpt_neox
layer = gn.layers[BLOCK - 1]
H = model.config.num_attention_heads
d = model.config.hidden_size
dh = d // H
cap_ids = torch.tensor([tok(" " + k).input_ids[0] for _, k in PAIRS])
n = len(PAIRS)

# --- The fixed weights of head 6.3 ---------------------------------------------------------------
# query_key_value packs, per head, [q (32 rows); k (32 rows); v (32 rows)]: view as (head, 96, 128).
W_qkv = layer.attention.query_key_value.weight.detach().view(H, 3 * dh, d)
b_qkv = layer.attention.query_key_value.bias.detach().view(H, 3 * dh)
W_V, b_V = W_qkv[HEAD, 2 * dh:], b_qkv[HEAD, 2 * dh:]                 # (32, 128), (32,)
W_O = layer.attention.dense.weight.detach()[:, HEAD * dh:(HEAD + 1) * dh]  # (128, 32)
OV = W_O @ W_V                                                         # (128, 128), rank <= 32
G = model.lm_head.weight.detach()[:V] * gn.final_layer_norm.weight.detach()  # W_U diag(gamma): (V, 128)
eps = gn.final_layer_norm.eps
center = lambda t: t - t.mean(dim=-1, keepdim=True)

U, S, Vh = torch.linalg.svd(OV)
print(f"Head {BLOCK}.{HEAD}:  W_V {tuple(W_V.shape)}  W_O {tuple(W_O.shape)}  OV = W_O @ W_V {tuple(OV.shape)}")
print(f"  singular values of OV, largest 5: " + "  ".join(f"{s:.3f}" for s in S[:5].tolist()))
print(f"  numerical rank {int((S > 1e-5 * S[0]).sum())} of {d};  top direction holds {(S[0]**2 / (S**2).sum()).item():.1%} of the energy")

def metrics(L):                      # L[i, j] = score of capital j for country i
    D = torch.tensor([(L[i, i] - L[i, j]) - (L[j, i] - L[j, j]) for i, j in itertools.combinations(range(n), 2)])
    hits = ((L - L.mean(0, keepdim=True)).argmax(1) == torch.arange(n)).sum().item()
    return D.mean().item(), hits

for tname, template in TEMPLATES.items():
    x_country, sigma, dla = [], [], []
    for country, _ in PAIRS:
        ids = tok(template.format(country), return_tensors="pt").input_ids
        cpos = ids[0].tolist().index(tok(" " + country).input_ids[0])
        cap = {}
        hooks = [layer.input_layernorm.register_forward_hook(lambda m, i, o: cap.update(x=o[0])),
                 layer.attention.dense.register_forward_pre_hook(lambda m, a: cap.update(z=a[0][0, -1])),
                 gn.final_layer_norm.register_forward_hook(lambda m, i, o: cap.update(r=i[0][0, -1]))]
        with torch.no_grad():
            attn = model(ids, output_attentions=True).attentions[BLOCK - 1][0, HEAD, -1]   # (seq,)
        for h in hooks:
            h.remove()
        z_model = cap["z"][HEAD * dh:(HEAD + 1) * dh]                  # head 6.3's mixed value, as the model computed it
        z_manual = attn @ (cap["x"] @ W_V.T + b_V)                     # sum_pos a[pos] * (W_V x[pos] + b_V)
        assert torch.allclose(z_manual, z_model, atol=1e-4), (z_manual - z_model).abs().max()
        s = (center(cap["r"]).pow(2).mean() + eps).sqrt()              # the final LN's real scale for this prompt
        x_country.append(cap["x"][cpos]); sigma.append(s)
        dla.append(G @ center(W_O @ z_model) / s)                      # head 6.3's exact contribution to the logits
    X, sig = torch.stack(x_country), torch.stack(sigma)                # (15, 128), (15,)

    L_exact = torch.stack(dla)[:, cap_ids]
    L_ov = ((G[cap_ids] @ center(X @ OV.T).T) / sig).T                  # country vector through OV only
    coef = (X @ Vh.T) * S / sig[:, None]                               # (15, 128): s_k (v_k . x_i) / sigma_i
    Gu = G[cap_ids] @ center(U.T).T                                    # (15 capitals, 128): capital score of each u_k
    D_k = torch.tensor([metrics(coef[:, k:k + 1] * Gu[:, k][None, :])[0] for k in range(d)])  # sums to D(L_ov)

    print(f"\n[{tname}] {template.format('X')!r}   (hand-rebuilt head output matches the model: ok)")
    print(f"  head 6.3 direct contribution (exact):     mean D {metrics(L_exact)[0]:+.2f}, own boosted most {metrics(L_exact)[1]}/{n}")
    print(f"  country vector through OV only:           mean D {metrics(L_ov)[0]:+.2f}, own boosted most {metrics(L_ov)[1]}/{n}")
    print(f"  sum over the 128 singular directions:     {D_k.sum().item():+.2f}")
    order = D_k.argsort(descending=True)
    print("  directions carrying the most D:  " + ",  ".join(f"#{k + 1} (s={S[k]:.2f}) {D_k[k]:+.2f}" for k in order[:5].tolist()))
    cum = D_k.cumsum(0)
    print("  keep only the top r by singular value -> D:  " + "  ".join(f"r={r}: {cum[r - 1]:+.2f}" for r in (1, 2, 4, 8, 16, 32)))
    k_needed = int((D_k[order].cumsum(0) >= 0.9 * D_k.sum()).nonzero()[0]) + 1
    print(f"  directions needed for 90% of D (best first): {k_needed} of 32")
    if tname == "flew-to":
        k = order[0].item()
        out_dir = G @ center(U[:, k])                                  # what u_k does to every token's score
        sgn = torch.sign((coef[:, k] * Gu[torch.arange(n), k]).sum())  # orient so countries push toward capitals
        print(f"  direction #{k + 1}, oriented as countries use it: top tokens it promotes: "
              + ", ".join(repr(tok.decode([t])) for t in (sgn * out_dir).topk(12).indices.tolist()))
