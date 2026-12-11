"""Head 6.3 before training (step0) and after (main = step 143000): weights, movement, behaviour.
Each model is analysed with its own weights and its own activations; nothing is mixed across checkpoints
except the weight-movement comparison."""
import itertools
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "EleutherAI/pythia-14m"
REVISIONS = ["step0", "main"]
TEMPLATES = {"flew-to": "I flew to {} and landed in", "capital": "The capital of {} is"}
PAIRS = [("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"),
         ("Japan", "Tokyo"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("England", "London"),
         ("Greece", "Athens"), ("Ireland", "Dublin"), ("Austria", "Vienna"), ("Poland", "Warsaw"),
         ("Portugal", "Lisbon"), ("China", "Beijing"), ("Sweden", "Stockholm")]
BLOCK, HEAD = 6, 3

tok = AutoTokenizer.from_pretrained(MODEL, revision="main", clean_up_tokenization_spaces=False)
V = len(tok)
cap_ids = torch.tensor([tok(" " + k).input_ids[0] for _, k in PAIRS])
n = len(PAIRS)
center = lambda t: t - t.mean(dim=-1, keepdim=True)

def metrics(L):                      # L[i, j] = score of capital j for country i
    D = torch.tensor([(L[i, i] - L[i, j]) - (L[j, i] - L[j, j]) for i, j in itertools.combinations(range(n), 2)])
    hits = ((L - L.mean(0, keepdim=True)).argmax(1) == torch.arange(n)).sum().item()
    return D.mean().item(), hits

def head_weights(model):
    layer = model.gpt_neox.layers[BLOCK - 1]
    H, d = model.config.num_attention_heads, model.config.hidden_size
    dh = d // H
    W_qkv = layer.attention.query_key_value.weight.detach().view(H, 3 * dh, d)
    W_V = W_qkv[HEAD, 2 * dh:]                                            # (32, 128)
    W_O = layer.attention.dense.weight.detach()[:, HEAD * dh:(HEAD + 1) * dh]  # (128, 32)
    return W_V, W_O, W_O @ W_V

def behaviour(model, template):
    """Head 6.3's attention to the country, its exact direct effect on capital scores, and the whole model's."""
    gn = model.gpt_neox
    layer = gn.layers[BLOCK - 1]
    dh = model.config.hidden_size // model.config.num_attention_heads
    G = model.lm_head.weight.detach()[:V] * gn.final_layer_norm.weight.detach()
    attn_c, dla, full = [], [], []
    for country, _ in PAIRS:
        ids = tok(template.format(country), return_tensors="pt").input_ids
        cpos = ids[0].tolist().index(tok(" " + country).input_ids[0])
        cap = {}
        hooks = [layer.attention.dense.register_forward_pre_hook(lambda m, a: cap.update(z=a[0][0, -1])),
                 gn.final_layer_norm.register_forward_hook(lambda m, i, o: cap.update(r=i[0][0, -1]))]
        with torch.no_grad():
            out = model(ids, output_attentions=True)
        for h in hooks:
            h.remove()
        attn_c.append(out.attentions[BLOCK - 1][0, HEAD, -1, cpos].item())
        s = (center(cap["r"]).pow(2).mean() + gn.final_layer_norm.eps).sqrt()
        W_O = layer.attention.dense.weight.detach()[:, HEAD * dh:(HEAD + 1) * dh]
        dla.append((G @ center(W_O @ cap["z"][HEAD * dh:(HEAD + 1) * dh]) / s)[cap_ids])
        full.append(out.logits[0, -1, cap_ids])
    return sum(attn_c) / n, metrics(torch.stack(dla)), metrics(torch.stack(full))

def eff_rank(S):                     # exp(entropy of the energy distribution s_k^2 / sum s^2)
    p = S**2 / (S**2).sum()
    p = p[p > 0]
    return torch.exp(-(p * p.log()).sum()).item()

models, weights = {}, {}
for rev in REVISIONS:
    models[rev] = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=rev, dtype=torch.float32, use_safetensors=True, attn_implementation="eager"
    ).eval()
    weights[rev] = head_weights(models[rev])

print(f"Head {BLOCK}.{HEAD} weights")
print(f"  {'':8} {'|W_V|':>7} {'|W_O|':>7} {'|OV|':>7}   {'OV singular values (top 5)':34} {'s_32':>7} {'eff. rank':>9}")
for rev in REVISIONS:
    W_V, W_O, OV = weights[rev]
    S = torch.linalg.svdvals(OV)
    print(f"  {rev:8} {W_V.norm():7.3f} {W_O.norm():7.3f} {OV.norm():7.4f}   "
          f"{'  '.join(f'{s:.4f}' for s in S[:5].tolist()):34} {S[31]:7.4f} {eff_rank(S[:32]):9.1f}")

print("\nHow far training moved the weights (step0 -> main)")
for name, a, b in zip(["W_V", "W_O"], weights["step0"][:2], weights["main"][:2]):
    rel = (b - a).norm() / a.norm()
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
    print(f"  {name}: |final - init| / |init| = {rel:6.2f}    cosine(init, final) = {cos:+.3f}")
k = 10
for side, idx in (("input (right)", 2), ("output (left)", 0)):
    sv = [torch.linalg.svd(weights[rev][2]) for rev in REVISIONS]
    A, B = (sv[0][idx].T if idx == 2 else sv[0][idx]), (sv[1][idx].T if idx == 2 else sv[1][idx])
    overlap = (A[:, :k].T @ B[:, :k]).pow(2).sum() / k               # 1 = same subspace, chance = k/128
    print(f"  top-{k} OV {side} subspace overlap, init vs final: {overlap:.3f}   (chance {k / 128:.3f})")

print(f"\nHead {BLOCK}.{HEAD} behaviour (each checkpoint measured in its own model)")
print(f"  {'':8} {'template':9} {'attn last->country':>18} {'head 6.3 D':>11} {'whole-model D':>14} {'own boosted (model)':>20}")
for rev in REVISIONS:
    for tname, template in TEMPLATES.items():
        a, (d_head, _), (d_full, hits) = behaviour(models[rev], template)
        print(f"  {rev:8} {tname:9} {a:18.2f} {d_head:+11.2f} {d_full:+14.2f} {hits:>17}/{n}")
seq = len(tok(TEMPLATES["flew-to"].format("France")).input_ids)
print(f"  (uniform attention over a {seq}-token flew-to prompt would give 1/{seq} = {1 / seq:.2f})")
