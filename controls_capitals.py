"""Controls for the France->Paris test.
Control 1: prompts without the word "capital".   Control 2: many country/capital pairs, not just two.

For each template we build L[i, j] = logit of capital j after the prompt filled with country i.
Swap test for a pair (i, j):  D = (L[i,i] - L[i,j]) - (L[j,i] - L[j,j])
  = how much the "own capital minus other capital" gap changes when the country is swapped.
  D > 0 means each country pushes toward its own capital. France/Italy in the last script gave D = +1.995.
"""
import itertools
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REVISION = "EleutherAI/pythia-14m", "main"
TEMPLATES = {
    "capital":   "The capital of {} is",          # original
    "flew-to":   "I flew to {} and landed in",    # control 1a: a city is expected, no "capital"
    "weather":   "The weather in {} is",          # control 1b: no city expected
}
PAIRS = [("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"),
         ("Japan", "Tokyo"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("England", "London"),
         ("Greece", "Athens"), ("Ireland", "Dublin"), ("Austria", "Vienna"), ("Poland", "Warsaw"),
         ("Portugal", "Lisbon"), ("China", "Beijing"), ("Kenya", "Nairobi"), ("Sweden", "Stockholm")]

tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, clean_up_tokenization_spaces=False)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.float32, use_safetensors=True
).eval()
V = len(tok)

def single_token(word):
    ids = tok(" " + word).input_ids
    return ids[0] if len(ids) == 1 else None

kept = [(c, k, single_token(k)) for c, k in PAIRS if single_token(c) and single_token(k)]
dropped = [f"{c}/{k}" for c, k in PAIRS if not (single_token(c) and single_token(k))]
countries = [c for c, _, _ in kept]
cap_ids = torch.tensor([i for _, _, i in kept])
n = len(kept)
print(f"Kept {n} pairs (country and capital each one token): " + ", ".join(f"{c}/{k}" for c, k, _ in kept))
print(f"Dropped (multi-token): {', '.join(dropped) or 'none'}")

for name, template in TEMPLATES.items():
    L = torch.empty(n, n)
    own_rank = []
    for i, country in enumerate(countries):
        ids = tok(template.format(country), return_tensors="pt").input_ids
        with torch.no_grad():
            logits = model(ids).logits[0, -1, :V]
        L[i] = logits[cap_ids]
        own_rank.append(int((logits > logits[cap_ids[i]]).sum()) + 1)

    D = torch.tensor([(L[i, i] - L[i, j]) - (L[j, i] - L[j, j])
                      for i, j in itertools.combinations(range(n), 2)])
    # Remove each capital's baseline popularity (its mean over all prompts), then ask:
    # for each country prompt, is its own capital the most boosted of the n capitals? Chance = 1/n.
    Lc = L - L.mean(dim=0, keepdim=True)
    hits = (Lc.argmax(dim=1) == torch.arange(n)).sum().item()
    fi = (countries.index("France"), countries.index("Italy"))
    d_fi = (L[fi[0], fi[0]] - L[fi[0], fi[1]]) - (L[fi[1], fi[0]] - L[fi[1], fi[1]])

    print(f"\n[{name}]  {template.format('X')!r}")
    print(f"  France/Italy swap D        = {d_fi.item():+.3f}")
    print(f"  all {len(D)} pairs: mean D = {D.mean().item():+.3f}, median {D.median().item():+.3f}, "
          f"D > 0 in {(D > 0).float().mean().item():.0%} (chance 50%)")
    print(f"  own capital most boosted   = {hits}/{n} prompts (chance {1/n:.0%})")
    print(f"  own capital's rank in full vocab: median {sorted(own_rank)[n // 2]}, "
          f"best {min(own_rank)} ({countries[own_rank.index(min(own_rank))]})")
