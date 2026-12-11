"""Step 3: which components matter on real text, and does that line up with their spectral entropy?

For each of the 24 heads and 6 MLPs, mean-ablate it at EVERY position (replace its output with its average over
all positions and sequences) and measure the rise in next-token cross-entropy on Pile text.
Then compare importance with the atlas (results/spectral_atlas.csv, from spectral_atlas.py).
Needs data/pile_sample.jsonl (from fetch_pile.py). Writes results/importance.csv."""
import csv
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REVISION = "EleutherAI/pythia-14m", "main"
SEQ_LEN, N_SEQ, BATCH = 128, 256, 8

tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, clean_up_tokenization_spaces=False)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32, use_safetensors=True).eval()
gn, cfg = model.gpt_neox, model.config
H, dh = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads

# --- Data: the first SEQ_LEN tokens of each of the first N_SEQ documents that are long enough -------------
seqs = []
for line in open("data/pile_sample.jsonl"):
    ids = tok(json.loads(line)["text"]).input_ids
    if len(ids) >= SEQ_LEN:
        seqs.append(ids[:SEQ_LEN])
    if len(seqs) == N_SEQ:
        break
X = torch.tensor(seqs)                                    # (N_SEQ, SEQ_LEN)
print(f"{len(seqs)} sequences x {SEQ_LEN} tokens = {X.numel():,} tokens")

def per_seq_loss(hooks=()):
    """Mean next-token cross-entropy for each sequence, with the given (module, kind, fn) hooks attached."""
    handles = [m.register_forward_pre_hook(fn) if kind == "pre" else m.register_forward_hook(fn) for m, kind, fn in hooks]
    out = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH):
            x = X[i:i + BATCH]
            logits = model(x).logits[:, :-1]
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                                     reduction="none").view(len(x), -1)
            out.append(loss.mean(1))
    for h in handles:
        h.remove()
    return torch.cat(out)

# --- Means to ablate with: every head's 32-dim slice (input to attention.dense) and every MLP output ----
sums = {}
def record_head(b):
    def fn(m, args):
        z = args[0].reshape(-1, H, dh)                    # (batch*seq, head, 32)
        sums.setdefault(("head", b), []).append(z.mean(0))
    return fn
def record_mlp(b):
    def fn(m, i, o):
        sums.setdefault(("mlp", b), []).append(o.reshape(-1, o.shape[-1]).mean(0))
    return fn
rec = [(layer.attention.dense, "pre", record_head(b)) for b, layer in enumerate(gn.layers, 1)] + \
      [(layer.mlp, "fwd", record_mlp(b)) for b, layer in enumerate(gn.layers, 1)]
clean = per_seq_loss(rec)                                 # equal-size batches, so the mean of batch means is exact
means = {k: torch.stack(v).mean(0) for k, v in sums.items()}
print(f"clean loss: {clean.mean():.4f} nats/token")

def ablate_head(b, h):
    def fn(m, args):
        z = args[0].clone()
        z[..., h * dh:(h + 1) * dh] = means["head", b][h]
        return (z,) + args[1:]
    return [(gn.layers[b - 1].attention.dense, "pre", fn)]
def ablate_mlp(b):
    return [(gn.layers[b - 1].mlp, "fwd", lambda m, i, o: means["mlp", b].expand_as(o))]

rows = []
components = [("head", f"{b}.{h}", ablate_head(b, h)) for b in range(1, 7) for h in range(H)] + \
             [("mlp", f"{b}", ablate_mlp(b)) for b in range(1, 7)]
for kind, name, hooks in components:
    d = per_seq_loss(hooks) - clean                       # paired difference per sequence
    rows.append(dict(kind=kind, name=name, delta_loss=d.mean().item(), se=(d.std() / len(d) ** 0.5).item()))

# --- Compare with the atlas ---------------------------------------------------------------------------
atlas = {(r["group"], r["map"]): r for r in csv.DictReader(open("results/spectral_atlas.csv"))}
for r in rows:
    if r["kind"] == "head":
        for g in ("OV", "QK"):
            a = atlas[g, r["name"]]
            r[f"{g}_S"] = float(a["S_norm_final"])
            r[f"{g}_dS"] = float(a["S_norm_final"]) - float(a["S_norm_step0"])
    else:
        a = atlas["MLP_in", r["name"]]
        r["MLP_in_S"] = float(a["S_norm_final"])

print(f"\n{'component':10} {'d loss':>8} {'+/- se':>7}   {'OV S':>5} {'QK S':>5}")
for r in sorted(rows, key=lambda r: -r["delta_loss"]):
    ent = (f"{r['OV_S']:>5.3f} {r['QK_S']:>5.3f}" if r["kind"] == "head" else f"MLP_in S {r['MLP_in_S']:.3f}")
    print(f"{r['kind'] + ' ' + r['name']:10} {r['delta_loss']:>+8.4f} {r['se']:>7.4f}   {ent}")

def spearman(a, b):
    ra, rb = (torch.tensor(v).argsort().argsort().float() for v in (a, b))
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()

heads = [r for r in rows if r["kind"] == "head"]
imp = [r["delta_loss"] for r in heads]
print("\nSpearman correlation across the 24 heads, importance vs:")
for col, label in [("OV_S", "OV entropy (final)"), ("QK_S", "QK entropy (final)"),
                   ("OV_dS", "OV entropy change from step0"), ("QK_dS", "QK entropy change from step0")]:
    print(f"  {label:32} {spearman(imp, [r[col] for r in heads]):+.2f}")
print("  (negative = lower entropy / bigger drop goes with more importance; |rho| > 0.41 is p < 0.05 for n = 24)")

with open("results/importance.csv", "w", newline="") as f:
    keys = ["kind", "name", "delta_loss", "se", "OV_S", "QK_S", "OV_dS", "QK_dS", "MLP_in_S"]
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows({k: r.get(k, "") for k in keys} for r in rows)
print("\nwrote results/importance.csv")
