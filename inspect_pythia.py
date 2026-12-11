"""Lesson 1: one real weight matrix of Pythia-14m, seen inside a forward pass."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "EleutherAI/pythia-14m"
REVISION = "main"  # "main" is the final training checkpoint (step 143000)
PROMPT = "The capital of France is"

# Load the tokenizer and the weights (safetensors only), on CPU, float32, eval mode.
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, clean_up_tokenization_spaces=False)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.float32, use_safetensors=True
).eval()

# --- 1. Tokens -------------------------------------------------------------
ids = tok(PROMPT, return_tensors="pt").input_ids  # shape (1, seq_len)
print(f"Prompt: {PROMPT!r}  ->  {ids.shape[1]} tokens")
for pos, i in enumerate(ids[0].tolist()):
    print(f"  pos {pos}: id {i:5d}  {tok.decode([i])!r}")

# --- 2. Hook the projection we care about, then run the model ---------------
block = model.gpt_neox.layers[0]           # first transformer block
proj = block.mlp.dense_h_to_4h             # nn.Linear: d_model -> 4*d_model
captured = {}

def save_io(module, inputs, output):
    captured["x"] = inputs[0].detach()     # what flowed IN to the projection
    captured["y"] = output.detach()        # what came OUT of it

handle = proj.register_forward_hook(save_io)
with torch.no_grad():
    logits = model(ids).logits             # shape (1, seq_len, vocab)
handle.remove()

probs = logits[0, -1].softmax(dim=-1)      # next-token distribution after the last token
top = probs.topk(5)
print("\nTop 5 next tokens:")
for p, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"  {p:6.2%}  id {i:5d}  {tok.decode([i])!r}")

# --- 3. Learned tensors in block 0 -----------------------------------------
print("\nLearned tensors in block 0:")
for name, param in block.named_parameters():
    print(f"  {name:40s} {tuple(param.shape)}")

# --- 4. Reproduce the projection by hand for the last token ----------------
W = proj.weight.detach()                   # FIXED by training: (out, in)
b = proj.bias.detach()                     # FIXED by training: (out,)
x = captured["x"][0, -1]                   # PROMPT-DEPENDENT activation, last token: (in,)
y_model = captured["y"][0, -1]             # what the model actually computed: (out,)
y_manual = W @ x + b

print("\nProjection  y = W @ x + b  for the last token:")
print(f"  x {tuple(x.shape)}  W {tuple(W.shape)}  b {tuple(b.shape)}  y {tuple(y_manual.shape)}")
print(f"  max |manual - model| = {(y_manual - y_model).abs().max().item():.2e}")
print(f"  allclose(atol=1e-5): {torch.allclose(y_manual, y_model, atol=1e-5)}")

# --- 5. Spectrum of the fixed matrix W --------------------------------------
U, S, Vh = torch.linalg.svd(W, full_matrices=False)   # W = U @ diag(S) @ Vh
print(f"\nSingular values of W: {S.numel()} of them, largest 5:")
print("  " + "  ".join(f"{s:.3f}" for s in S[:5].tolist()))
print(f"  smallest: {S[-1].item():.3f}")

# How this particular x meets the fixed directions of W:
v1, u1 = Vh[0], U[:, 0]                    # top right (input) / left (output) singular vectors
print(f"\n  x . v1 = {(x @ v1).item():+.3f}   (component of this prompt's x along W's top input direction)")
print(f"  |x|    = {x.norm().item():.3f}")
print(f"  that component leaves W as {S[0].item():.3f} * ({(x @ v1).item():+.3f}) * u1, with u1 of shape {tuple(u1.shape)}")
