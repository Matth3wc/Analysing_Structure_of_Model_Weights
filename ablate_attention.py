"""Mean-ablation: does block 4's attention carry the country to the last position?
For one component (a block's attention or MLP output), at the LAST position only, replace the country-specific
output with its mean over the 15 country prompts. Then rerun the swap test on the model's real final output.
Blocks are numbered 1-6 as in logit_lens.py, so "block 4" is gn.layers[3]."""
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
V, gn = len(tok), model.gpt_neox
cap_ids = torch.tensor([tok(" " + k).input_ids[0] for _, k in PAIRS])
n = len(PAIRS)

def first(o):                      # attention returns a tuple (output, weights); MLP returns a tensor
    return o[0] if isinstance(o, tuple) else o

def run(prompt, module=None, replacement=None, record=None):
    """Final-position logits. Optionally record or replace `module`'s output at the last position."""
    def hook(m, i, o):
        out = first(o)
        if record is not None:
            record.append(out[0, -1].clone())
        if replacement is not None:
            out = out.clone()
            out[0, -1] = replacement
            return (out,) + tuple(o[1:]) if isinstance(o, tuple) else out
    h = module.register_forward_hook(hook) if module is not None else None
    with torch.no_grad():
        logits = model(tok(prompt, return_tensors="pt").input_ids).logits[0, -1, :V]
    if h:
        h.remove()
    return logits

def metrics(S):                    # S: (country, V) final logits
    L = S[:, cap_ids]
    D = torch.tensor([(L[i, i] - L[i, j]) - (L[j, i] - L[j, j]) for i, j in itertools.combinations(range(n), 2)])
    hits = ((L - L.mean(0, keepdim=True)).argmax(1) == torch.arange(n)).sum().item()
    ranks = sorted(int((S[i] > S[i, cap_ids[i]]).sum()) + 1 for i in range(n))
    return D.mean().item(), (D > 0).float().mean().item(), hits, ranks[n // 2]

for tname, template in TEMPLATES.items():
    prompts = [template.format(c) for c, _ in PAIRS]
    clean = torch.stack([run(p) for p in prompts])
    print(f"\n[{tname}] {template.format('X')!r}")
    print(f"  {'condition':22} {'mean D':>7} {'D>0':>5} {'own boosted most':>17} {'median own rank':>16}")
    d, frac, hits, med = metrics(clean)
    print(f"  {'clean (no ablation)':22} {d:>+7.2f} {frac:>5.0%} {hits:>14}/{n} {med:>16}")
    for k, layer in enumerate(gn.layers):
        for part, module in (("attention", layer.attention), ("MLP", layer.mlp)):
            rec = []
            for p in prompts:
                run(p, module, record=rec)
            mean_out = torch.stack(rec).mean(0)                  # average over the 15 countries
            ablated = torch.stack([run(p, module, replacement=mean_out) for p in prompts])
            d, frac, hits, med = metrics(ablated)
            print(f"  {f'block {k + 1} {part}':22} {d:>+7.2f} {frac:>5.0%} {hits:>14}/{n} {med:>16}")
