"""Logit lens: at the LAST position, read the residual stream after each block through the model's own
final LayerNorm + lm_head, as if the model stopped there. Where does the right capital first appear?"""
import itertools
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REVISION = "EleutherAI/pythia-14m", "main"
TEMPLATES = {"flew-to": "I flew to {} and landed in", "capital": "The capital of {} is"}
PAIRS = [("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"),
         ("Japan", "Tokyo"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("England", "London"),
         ("Greece", "Athens"), ("Ireland", "Dublin"), ("Austria", "Vienna"), ("Poland", "Warsaw"),
         ("Portugal", "Lisbon"), ("China", "Beijing"), ("Sweden", "Stockholm")]

tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, clean_up_tokenization_spaces=False)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.float32, use_safetensors=True
).eval()
V = len(tok)
gn = model.gpt_neox
cap_ids = torch.tensor([tok(" " + k).input_ids[0] for _, k in PAIRS])
n, n_layers = len(PAIRS), len(gn.layers)
names = ["embedding"] + [f"block {k + 1}" for k in range(n_layers)]

def lens(prompt):
    """Return (n_layers+1, V) logits read at the last position, plus the model's real logits."""
    resid = [None] * (n_layers + 1)
    hooks = [gn.embed_in.register_forward_hook(lambda m, i, o: resid.__setitem__(0, o[0, -1]))]
    for k, layer in enumerate(gn.layers):
        hooks.append(layer.register_forward_hook(
            lambda m, i, o, k=k: resid.__setitem__(k + 1, (o[0] if isinstance(o, tuple) else o)[0, -1])))
    with torch.no_grad():
        real = model(tok(prompt, return_tensors="pt").input_ids).logits[0, -1, :V]
        out = model.lm_head(gn.final_layer_norm(torch.stack(resid)))[:, :V]
    for h in hooks:
        h.remove()
    return out, real

for tname, template in TEMPLATES.items():
    per_country = []
    for i, (country, _) in enumerate(PAIRS):
        out, real = lens(template.format(country))
        assert torch.allclose(out[-1], real, atol=1e-4), "lens after last block must equal the real output"
        per_country.append(out)
        if country == "France":
            print(f"\n{template.format(country)!r}: top 3 by layer")
            for name, row in zip(names, out):
                print(f"  {name:9}  " + ", ".join(f"{tok.decode([t])!r}" for t in row.topk(3).indices.tolist())
                      + f"    ' Paris' rank {int((row > row[cap_ids[0]]).sum()) + 1}")
    A = torch.stack(per_country)                       # (country, layer, V)
    print(f"\n[{tname}] {template.format('X')!r}  - across all {n} countries   (check: final lens == model output: ok)")
    print(f"  {'layer':9}  {'median own-capital rank':>24}  {'own boosted most':>16}  {'mean D':>7}  {'D>0':>5}")
    for li, name in enumerate(names):
        S = A[:, li]                                   # (country, V)
        L = S[:, cap_ids]
        ranks = sorted(int((S[i] > S[i, cap_ids[i]]).sum()) + 1 for i in range(n))
        hits = ((L - L.mean(0, keepdim=True)).argmax(1) == torch.arange(n)).sum().item()
        D = torch.tensor([(L[i, i] - L[i, j]) - (L[j, i] - L[j, j]) for i, j in itertools.combinations(range(n), 2)])
        print(f"  {name:9}  {ranks[n // 2]:>24}  {hits:>13}/{n}  {D.mean().item():>+7.2f}  {(D > 0).float().mean().item():>5.0%}")
