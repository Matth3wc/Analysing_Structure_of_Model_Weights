"""Is the entanglement spectrum an importance spectrum? Ablate singular directions of single maps on Pile text.

For a map M = U S V^T (from spectral_atlas.maps, LayerNorm gain folded in), the map's output is
sum_k s_k u_k (v_k . x). Ablating a set of directions Q (columns of U, or random mixtures of them) means:
replace the output's coefficients along Q with their mean over the text (mean-ablation, as in importance.py).
We compare the loss increase from each direction with its share of the spectrum, p_k = s_k^2 / sum s^2.
Needs data/pile_sample.jsonl (fetch_pile.py). Writes results/direction_ablation.csv."""
import csv
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spectral_atlas import maps

MODEL, REVISION = "EleutherAI/pythia-14m", "main"
SEQ_LEN, N_SEQ, BATCH = 128, 256, 8
SINGLES_TOP, SINGLES_BOTTOM = 12, 6
BLOCK_SIZES = {"unembed": [1, 2, 4, 8, 16, 32, 64], "MLP_in": [1, 2, 4, 8, 16, 32, 64], "OV": [1, 2, 4, 8, 16, 32]}  # r=32 = whole head: must match importance.py (+0.590)
torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, clean_up_tokenization_spaces=False)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32, use_safetensors=True).eval()
gn = model.gpt_neox
V, dh = len(tok), model.config.hidden_size // model.config.num_attention_heads

# Same text as importance.py: first SEQ_LEN tokens of the first N_SEQ documents that are long enough.
seqs = []
for line in open("data/pile_sample.jsonl"):
    ids = tok(json.loads(line)["text"]).input_ids
    if len(ids) >= SEQ_LEN:
        seqs.append(ids[:SEQ_LEN])
    if len(seqs) == N_SEQ:
        break
X = torch.tensor(seqs)

# --- The three maps, and where their outputs live in the running model ------------------------------
atlas = {(g, n): M for g, n, M, _ in maps(model)}
HEAD_B, HEAD_H = 1, 2
W_O_h = gn.layers[HEAD_B - 1].attention.dense.weight.detach()[:, HEAD_H * dh:(HEAD_H + 1) * dh]
TARGETS = {
    # name: (matrix, module to hook, readout: (inputs, output) -> output coordinates of M)
    "unembed": (atlas["unembed", "lm_head"], model.lm_head, lambda i, o: o[..., :V]),
    "MLP_in": (atlas["MLP_in", "1"], gn.layers[0].mlp.dense_h_to_4h, lambda i, o: o),
    "OV": (atlas["OV", f"{HEAD_B}.{HEAD_H}"], gn.layers[HEAD_B - 1].attention.dense,
           lambda i, o: i[0][..., HEAD_H * dh:(HEAD_H + 1) * dh] @ W_O_h.T),   # this head's write into the stream
}
LABEL = {"unembed": "unembedding (lm_head)", "MLP_in": "block 1 MLP input", "OV": f"head {HEAD_B}.{HEAD_H} OV"}

def mean_loss(hook=None):
    """Mean next-token loss per sequence; `hook` = (module, fn) forward hook, optional."""
    h = hook[0].register_forward_hook(hook[1]) if hook else None
    out = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH):
            x = X[i:i + BATCH]
            lg = model(x).logits[:, :-1]
            out.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1),
                                                         reduction="none").view(len(x), -1).mean(1))
    if h:
        h.remove()
    return torch.cat(out)

# Mean of each map's output over all tokens (to ablate toward), recorded in one clean pass.
sums = {name: [] for name in TARGETS}
hooks = [m.register_forward_hook(lambda mod, i, o, name=name, read=read: sums[name].append(read(i, o).reshape(-1, read(i, o).shape[-1]).mean(0)))
         for name, (_, m, read) in TARGETS.items()]
clean = mean_loss()
for h in hooks:
    h.remove()
means = {name: torch.stack(v).mean(0) for name, v in sums.items()}
print(f"clean loss {clean.mean():.4f} nats/token on {X.numel():,} tokens")

def ablation_hook(name, Q):
    """Mean-ablate the output of map `name` along the orthonormal columns of Q."""
    _, module, read = TARGETS[name]
    mu = means[name] @ Q
    def fn(mod, i, o):
        c = read(i, o) @ Q                                  # coefficients along Q, per token
        o = o.clone()
        n = Q.shape[0]
        o[..., :n] += (mu - c) @ Q.T
        return o
    return module, fn

rows = []
def run(name, kind, k_or_r, Q):
    d = mean_loss(ablation_hook(name, Q)) - clean
    rows.append(dict(map=name, kind=kind, k_or_r=k_or_r, delta_loss=d.mean().item(), se=(d.std() / len(d) ** 0.5).item()))
    return rows[-1]

for name, (M, _, _) in TARGETS.items():
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    rank = int((S > 1e-6 * S[0]).sum())
    U, S = U[:, :rank], S[:rank]
    p = S**2 / (S**2).sum()
    print(f"\n=== {LABEL[name]}   shape {tuple(M.shape)}, rank {rank}, e^S = {torch.exp(-(p * p.log()).sum()):.1f}")
    print(f"  single directions   {'k':>4} {'p_k':>7} {'d loss':>9} {'+/- se':>7}")
    singles = list(range(SINGLES_TOP)) + list(range(rank - SINGLES_BOTTOM, rank))
    for k in singles:
        r = run(name, "single", k + 1, U[:, k:k + 1])
        r["p_k"] = p[k].item()
        print(f"  {'':19} {k + 1:>4} {p[k]:>7.4f} {r['delta_loss']:>+9.4f} {r['se']:>7.4f}")
    sp = [r for r in rows if r["map"] == name and r["kind"] == "single"]
    rk = lambda v: torch.tensor(v).argsort().argsort().float()
    rho = torch.corrcoef(torch.stack([rk([r["p_k"] for r in sp]), rk([r["delta_loss"] for r in sp])]))[0, 1]
    print(f"  Spearman(p_k, d loss) over these {len(sp)} directions: {rho:+.2f}")
    print(f"  blocks of r directions   {'r':>4} {'energy':>7}  {'top r':>9} {'random r':>9} {'bottom r':>9}")
    for r_ in BLOCK_SIZES[name]:
        R = U @ torch.linalg.qr(torch.randn(rank, r_))[0]   # r random orthonormal mixtures of the map's directions
        t, rnd, b = (run(name, kind, r_, Q)["delta_loss"] for kind, Q in
                     (("top", U[:, :r_]), ("random", R), ("bottom", U[:, rank - r_:])))
        print(f"  {'':24} {r_:>4} {p[:r_].sum():>7.3f}  {t:>+9.4f} {rnd:>+9.4f} {b:>+9.4f}")

with open("results/direction_ablation.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["map", "kind", "k_or_r", "p_k", "delta_loss", "se"])
    w.writeheader()
    w.writerows({k: r.get(k, "") for k in w.fieldnames} for r in rows)
print("\nwrote results/direction_ablation.csv")
