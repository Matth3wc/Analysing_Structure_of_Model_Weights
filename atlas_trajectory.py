"""The spectral atlas (spectral_atlas.py) at 29 training checkpoints: when does each map become ordered?
Writes results/atlas_trajectory.csv (one row per checkpoint x map)."""
import csv
import os
import torch
from transformers import AutoModelForCausalLM

from spectral_atlas import MODEL, check_fold, entropies, maps

STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 10000, 13000,
         16000, 20000, 26000, 33000, 43000, 56000, 73000, 95000, 120000, 143000]   # same as trajectory.py
SHOW = [0, 512, 1000, 2000, 4000, 8000, 16000, 33000, 56000, 73000, 143000]       # rows printed
GROUPS = ["embed", "OV", "QK", "MLP_in", "MLP_out", "unembed"]
TRACKED = {                                                                       # named maps / sets to print
    "unembed S": [("unembed", "lm_head")],
    "OV blk1 1-3": [("OV", "1.1"), ("OV", "1.2"), ("OV", "1.3")],
    "OV 6.3": [("OV", "6.3")],
    "OV spreaders": [("OV", n) for n in ("4.0", "4.1", "4.3", "5.2", "6.0", "6.2")],
    "QK 4.0": [("QK", "4.0")],
    "MLP_in 3,6": [("MLP_in", "3"), ("MLP_in", "6")],
}

S = {}                                    # (step, group, name) -> entropies dict
for step in STEPS:
    rev = "main" if step == 143000 else f"step{step}"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=rev, dtype=torch.float32, use_safetensors=True).eval()
    with torch.no_grad():
        check_fold(model)
        for group, name, M, r_max in maps(model):
            S[step, group, name] = entropies(M, r_max)[1]
    del model
    print(f"  step {step:>6} done", flush=True)
keys = [(g, n) for (st, g, n) in S if st == 0]
mean = lambda step, items, m="S_norm": sum(S[step, g, n][m] for g, n in items) / len(items)

print("\nMean S/ln r_max by group (1 = all directions equal)")
print(f"{'step':>7} " + " ".join(f"{g:>8}" for g in GROUPS) + f"   {'unembed p1':>10}")
for st in SHOW:
    row = [mean(st, [(g, n) for g, n in keys if g == grp]) for grp in GROUPS]
    print(f"{st:>7} " + " ".join(f"{v:>8.3f}" for v in row) + f"   {S[st, 'unembed', 'lm_head']['p1']:>10.3f}")

print("\nTracked maps (mean S/ln r_max)")
print(f"{'step':>7} " + " ".join(f"{k:>13}" for k in TRACKED))
for st in SHOW:
    print(f"{st:>7} " + " ".join(f"{mean(st, v):>13.3f}" for v in TRACKED.values()))

# When does each map get halfway from its step0 entropy to its final entropy?
print("\nStep at which each map first reaches half of its total change (maps that changed by >= 0.03)")
half = {}
for g, n in keys:
    s0, sf = S[0, g, n]["S_norm"], S[143000, g, n]["S_norm"]
    if abs(sf - s0) < 0.03:
        continue
    half[g, n] = next(st for st in STEPS if abs(S[st, g, n]["S_norm"] - s0) >= 0.5 * abs(sf - s0))
for grp in GROUPS:
    hs = sorted(st for (g, _), st in half.items() if g == grp)
    if hs:
        print(f"  {grp:8} n={len(hs):2}  median {hs[len(hs) // 2]:>6}   earliest {hs[0]:>6}   latest {hs[-1]:>6}")
print("  earliest maps: " + ", ".join(f"{g} {n} @{st}" for (g, n), st in sorted(half.items(), key=lambda x: x[1])[:6]))
print("  latest maps:   " + ", ".join(f"{g} {n} @{st}" for (g, n), st in sorted(half.items(), key=lambda x: x[1])[-6:]))

# Which maps move most across the 56k -> 73k window, compared with a window of equal length just before?
win = sorted(keys, key=lambda k: -abs(S[73000, k[0], k[1]]["S_norm"] - S[56000, k[0], k[1]]["S_norm"]))
print("\nLargest entropy changes, step 56000 -> 73000 (and 33000 -> 56000 for comparison):")
for g, n in win[:8]:
    d1 = S[73000, g, n]["S_norm"] - S[56000, g, n]["S_norm"]
    d0 = S[56000, g, n]["S_norm"] - S[33000, g, n]["S_norm"]
    print(f"  {g:8} {n:8} {d1:+.3f}   (previous window {d0:+.3f})")

os.makedirs("results", exist_ok=True)
with open("results/atlas_trajectory.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "group", "map", "r_max", "S_norm", "eff_rank", "S2", "p1"])
    for (st, g, n), e in S.items():
        w.writerow([st, g, n, e["r_max"], round(e["S_norm"], 5), round(e["eff_rank"], 3), round(e["S2"], 5), round(e["p1"], 5)])
print("\nwrote results/atlas_trajectory.csv")
