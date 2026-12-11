"""Head 6.3 across training: when do its behaviour and its weight structure appear?
Loads one checkpoint at a time (each ~28 MB, safetensors) and writes results/trajectory.csv."""
import csv
import itertools
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "EleutherAI/pythia-14m"
STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 10000, 13000,
         16000, 20000, 26000, 33000, 43000, 56000, 73000, 95000, 120000, 143000]
TEMPLATES = {"flew-to": "I flew to {} and landed in", "capital": "The capital of {} is"}
PAIRS = [("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"),
         ("Japan", "Tokyo"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("England", "London"),
         ("Greece", "Athens"), ("Ireland", "Dublin"), ("Austria", "Vienna"), ("Poland", "Warsaw"),
         ("Portugal", "Lisbon"), ("China", "Beijing"), ("Sweden", "Stockholm")]
BLOCK, HEAD, K = 6, 3, 10

tok = AutoTokenizer.from_pretrained(MODEL, revision="main", clean_up_tokenization_spaces=False)
V = len(tok)
cap_ids = torch.tensor([tok(" " + k).input_ids[0] for _, k in PAIRS])
n = len(PAIRS)
center = lambda t: t - t.mean(dim=-1, keepdim=True)

def load(step):
    rev = "main" if step == 143000 else f"step{step}"
    return AutoModelForCausalLM.from_pretrained(
        MODEL, revision=rev, dtype=torch.float32, use_safetensors=True, attn_implementation="eager"
    ).eval()

def ov(model, block, head):
    layer = model.gpt_neox.layers[block - 1]
    H, d = model.config.num_attention_heads, model.config.hidden_size
    dh = d // H
    W_V = layer.attention.query_key_value.weight.detach().view(H, 3 * dh, d)[head, 2 * dh:]
    W_O = layer.attention.dense.weight.detach()[:, head * dh:(head + 1) * dh]
    return W_O @ W_V

def eff_rank(M):                     # exp(entropy of s_k^2 / sum s^2), over the 32 possible directions
    S = torch.linalg.svdvals(M)[:32]
    p = S**2 / (S**2).sum()
    return torch.exp(-(p * p.clamp_min(1e-30).log()).sum()).item()

def overlap(A, B):                   # top-K subspaces: 1 = identical, chance = K/128
    return ((A[:, :K].T @ B[:, :K]).pow(2).sum() / K).item()

def metrics(L):
    D = torch.tensor([(L[i, i] - L[i, j]) - (L[j, i] - L[j, j]) for i, j in itertools.combinations(range(n), 2)])
    hits = ((L - L.mean(0, keepdim=True)).argmax(1) == torch.arange(n)).sum().item()
    return D.mean().item(), hits

def behaviour(model, template):
    gn = model.gpt_neox
    layer = gn.layers[BLOCK - 1]
    dh = model.config.hidden_size // model.config.num_attention_heads
    G = model.lm_head.weight.detach()[:V] * gn.final_layer_norm.weight.detach()
    W_O = layer.attention.dense.weight.detach()[:, HEAD * dh:(HEAD + 1) * dh]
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
        dla.append((G @ center(W_O @ cap["z"][HEAD * dh:(HEAD + 1) * dh]) / s)[cap_ids])
        full.append(out.logits[0, -1, cap_ids])
    return sum(attn_c) / n, metrics(torch.stack(dla))[0], *metrics(torch.stack(full))

final = load(143000)
U_f, _, Vh_f = torch.linalg.svd(ov(final, BLOCK, HEAD))
del final

rows = []
hdr = (f"{'step':>6} {'attn->country':>13} {'head D':>7} {'model D flew':>12} {'hits':>5} {'model D cap':>11}"
       f" {'|OV|':>6} {'eff rank':>8} {'others med':>10} {'in-overlap':>10} {'out-overlap':>11}")
print(hdr)
for step in STEPS:
    m = load(step)
    a, d_head, d_flew, hits = behaviour(m, TEMPLATES["flew-to"])
    _, _, d_cap, _ = behaviour(m, TEMPLATES["capital"])
    M = ov(m, BLOCK, HEAD)
    U, _, Vh = torch.linalg.svd(M)
    others = sorted(eff_rank(ov(m, b, h)) for b in range(1, 7) for h in range(4) if (b, h) != (BLOCK, HEAD))
    row = dict(step=step, attn_country=a, head_D=d_head, model_D_flew=d_flew, hits_flew=hits, model_D_capital=d_cap,
               ov_norm=M.norm().item(), eff_rank=eff_rank(M), others_eff_rank_median=others[len(others) // 2],
               in_overlap_final=overlap(Vh.T, Vh_f.T), out_overlap_final=overlap(U, U_f))
    rows.append(row)
    print(f"{step:>6} {a:>13.2f} {d_head:>+7.2f} {d_flew:>+12.2f} {hits:>3}/{n} {d_cap:>+11.2f}"
          f" {row['ov_norm']:>6.3f} {row['eff_rank']:>8.1f} {row['others_eff_rank_median']:>10.1f}"
          f" {row['in_overlap_final']:>10.3f} {row['out_overlap_final']:>11.3f}", flush=True)
    del m

os.makedirs("results", exist_ok=True)
with open("results/trajectory.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(f"\nwrote results/trajectory.csv   (overlap chance level = {K / 128:.3f}; uniform attention on flew-to = {1 / 7:.2f})")
