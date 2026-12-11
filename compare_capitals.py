"""Does Pythia-14m link France->Paris and Italy->Rome? Rank and score both targets under both prompts."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REVISION = "EleutherAI/pythia-14m", "main"
PROMPTS = {"France": "The capital of France is", "Italy": "The capital of Italy is"}
TARGETS = [" Paris", " Rome"]

tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, clean_up_tokenization_spaces=False)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.float32, use_safetensors=True
).eval()

target_ids = {}
for t in TARGETS:
    ids = tok(t).input_ids
    assert len(ids) == 1, f"{t!r} is not a single token: {ids}"
    target_ids[t] = ids[0]

V = len(tok)                                   # 50277 real tokens; the model pads its output to 50304
scores = {}
for country, prompt in PROMPTS.items():
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(ids).logits[0, -1, :V]  # next-token scores after the last prompt token
    logprobs = logits.log_softmax(dim=-1)
    print(f"\n{prompt!r}   top 5: " + ", ".join(
        f"{tok.decode([i])!r} {p:.1%}" for p, i in zip(*logprobs.exp().topk(5))))
    for t, i in target_ids.items():
        rank = int((logits > logits[i]).sum()) + 1    # 1 = most probable token
        scores[country, t] = logits[i].item()
        print(f"  {t!r:9}  rank {rank:5d} / {V}   prob {logprobs[i].exp().item():.4%}"
              f"   logprob {logprobs[i].item():7.3f}   logit {logits[i].item():7.3f}")

# Paris-vs-Rome preference. Logit gaps equal log-prob gaps (same softmax denominator within a prompt).
gap = {c: scores[c, " Paris"] - scores[c, " Rome"] for c in PROMPTS}
print("\nlogit(Paris) - logit(Rome):")
for c in PROMPTS:
    print(f"  {c:7}: {gap[c]:+.3f}   (Paris is e^{gap[c]:+.2f} = {torch.tensor(gap[c]).exp().item():.2f}x as likely as Rome)")
print(f"  change France -> Italy: {gap['Italy'] - gap['France']:+.3f}   (negative = swap shifts preference toward Rome)")
for t in TARGETS:
    print(f"  {t!r} logit change France -> Italy: {scores['Italy', t] - scores['France', t]:+.3f}")
