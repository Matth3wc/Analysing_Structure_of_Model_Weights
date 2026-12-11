"""Direct path: skip all 6 blocks. Score every token straight from a country's input embedding.
  raw:      scores = W_U @ e_country
  final-LN: scores = W_U @ final_ln(e_country)   (what the model outputs at the country's own position
                                                  if every block contributed nothing)
W_U = lm_head.weight (50304, 128), e_country = row of embed_in (128,). No prompt, no attention, no MLP.
"""
import itertools
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REVISION = "EleutherAI/pythia-14m", "main"
PAIRS = [("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"),
         ("Japan", "Tokyo"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("England", "London"),
         ("Greece", "Athens"), ("Ireland", "Dublin"), ("Austria", "Vienna"), ("Poland", "Warsaw"),
         ("Portugal", "Lisbon"), ("China", "Beijing"), ("Sweden", "Stockholm")]   # the 15 single-token pairs

tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, clean_up_tokenization_spaces=False)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.float32, use_safetensors=True
).eval()
V = len(tok)                                           # drop the 27 padding rows
E = model.gpt_neox.embed_in.weight.detach()[:V]        # (V, 128) input vectors
W_U = model.lm_head.weight.detach()[:V]                # (V, 128) output vectors
final_ln = model.gpt_neox.final_layer_norm

def tid(word):
    ids = tok(" " + word).input_ids
    assert len(ids) == 1, word
    return ids[0]

country_ids = torch.tensor([tid(c) for c, _ in PAIRS])
cap_ids = torch.tensor([tid(k) for _, k in PAIRS])
countries = [c for c, _ in PAIRS]
n = len(PAIRS)

with torch.no_grad():
    variants = {"raw": E[country_ids] @ W_U.T,                        # (n, V)
                "final-LN": final_ln(E[country_ids]) @ W_U.T}

for name, S in variants.items():
    L = S[:, cap_ids]                                  # L[i, j] = score of capital j from country i
    D = torch.tensor([(L[i, i] - L[i, j]) - (L[j, i] - L[j, j])
                      for i, j in itertools.combinations(range(n), 2)])
    hits = ((L - L.mean(0, keepdim=True)).argmax(1) == torch.arange(n)).sum().item()
    own_rank = [int((S[i] > S[i, cap_ids[i]]).sum()) + 1 for i in range(n)]
    print(f"\n[{name}]")
    print(f"  France/Italy swap D        = {(L[0,0] - L[0,1] - L[1,0] + L[1,1]).item():+.3f}")
    print(f"  all {len(D)} pairs: mean D = {D.mean().item():+.3f}, D > 0 in {(D > 0).float().mean().item():.0%} (chance 50%)")
    print(f"  own capital most boosted   = {hits}/{n} (chance {1/n:.0%})")
    print(f"  own capital's rank in full vocab: median {sorted(own_rank)[n // 2]}, "
          f"France->Paris {own_rank[0]}, Italy->Rome {own_rank[1]}")
    print("  top 10 tokens from ' France': " + ", ".join(repr(tok.decode([i])) for i in S[0].topk(10).indices.tolist()))
