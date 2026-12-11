"""Spectral atlas: the entanglement spectrum of every gauge-invariant learned map, final checkpoint vs step0.

A matrix W, normalised so sum(W**2) = 1, is a bipartite state on (output space) x (input space).
Its singular values s_k are Schmidt coefficients:  p_k = s_k^2 / sum s^2,   S = -sum p_k ln p_k.
We report S / ln(r_max) (0 = rank one, 1 = all r_max directions equal), e^S ("effective rank"),
the Renyi-2 entropy S2 = -ln sum p_k^2, and p_1 (share of the top direction).

Only maps that are unchanged by the model's symmetries are measured:
  * inside a head, any invertible 32x32 change of basis cancels -> use OV = W_O W_V and QK = W_Q^T W_K, never the parts
  * a LayerNorm's gain gamma can trade scale with the next matrix -> fold gamma into the matrix that reads it
  * every reader of the residual stream goes through a LayerNorm, which removes the mean -> project out the
    all-ones direction (C = I - 11^T/128) on every residual-stream side
Writes results/spectral_atlas.csv (summary) and results/spectral_atlas_spectra.csv (every singular value)."""
import csv
import math
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "EleutherAI/pythia-14m"
CHECKPOINTS = {"final": "main", "step0": "step0"}

tok = AutoTokenizer.from_pretrained(MODEL, revision="main", clean_up_tokenization_spaces=False)
V = len(tok)                                     # 50277 real tokens; drop the 27 padding rows

def maps(model):
    """Every gauge-invariant learned map, as (group, name, matrix, r_max)."""
    gn, cfg = model.gpt_neox, model.config
    d, H = cfg.hidden_size, cfg.num_attention_heads
    dh = d // H
    C = torch.eye(d) - torch.ones(d, d) / d      # removes the all-ones direction
    fold = lambda ln: torch.diag(ln.weight.detach()) @ C   # LayerNorm as a linear map (gamma * centre), sigma aside
    out = []
    # Embedding: row t is what token t writes into the residual stream.
    out.append(("embed", "embed_in", gn.embed_in.weight.detach()[:V] @ C, d - 1))
    for b, layer in enumerate(gn.layers, start=1):
        A_in = fold(layer.input_layernorm)               # attention reads LN_in(x)
        M_in = fold(layer.post_attention_layernorm)      # MLP reads LN_post(x) (parallel residual: same x)
        qkv = layer.attention.query_key_value.weight.detach().view(H, 3 * dh, d)
        W_O = layer.attention.dense.weight.detach()
        for h in range(H):
            W_Q, W_K, W_V = qkv[h, :dh] @ A_in, qkv[h, dh:2 * dh] @ A_in, qkv[h, 2 * dh:] @ A_in
            O_h = C @ W_O[:, h * dh:(h + 1) * dh]
            # OV: residual (source token) -> residual (destination). What the head moves.
            out.append(("OV", f"{b}.{h}", O_h @ W_V, dh))
            # QK: bilinear form x_dest^T (W_Q^T W_K) x_src, the attention score before softmax.
            # Pythia rotates 8 of the 32 q/k dims by position (rotary); this is the form at relative offset 0.
            out.append(("QK", f"{b}.{h}", W_Q.T @ W_K, dh))
        # MLP: 128 -> 512 neurons -> GELU (elementwise, so no product across it) -> 128.
        out.append(("MLP_in", f"{b}", layer.mlp.dense_h_to_4h.weight.detach() @ M_in, d - 1))
        out.append(("MLP_out", f"{b}", C @ layer.mlp.dense_4h_to_h.weight.detach(), d - 1))
    # Unembedding: row t scores token t from the final LayerNorm's output.
    out.append(("unembed", "lm_head", model.lm_head.weight.detach()[:V] @ fold(gn.final_layer_norm), d - 1))
    return out

def entropies(M, r_max):
    s = torch.linalg.svdvals(M.double())
    p = s**2 / (s**2).sum()
    p = p[p > 1e-15]
    S = -(p * p.log()).sum().item()
    return s.float(), dict(S_norm=S / math.log(r_max), eff_rank=math.exp(S), S2=-math.log((p**2).sum().item()),
                           p1=p[0].item(), r_max=r_max)

def check_fold(model):
    """LN(x) = gamma * C x / sigma + beta, so W @ LN(x) = (W diag(gamma) C) x / sigma + W beta. Verify on real weights."""
    ln = model.gpt_neox.layers[5].input_layernorm
    x = torch.randn(128) * 3 + 1
    sigma = ((x - x.mean()).pow(2).mean() + ln.eps).sqrt()
    C = torch.eye(128) - torch.ones(128, 128) / 128
    lhs = ln(x)
    rhs = torch.diag(ln.weight.detach()) @ C @ x / sigma + ln.bias.detach()
    assert torch.allclose(lhs, rhs, atol=1e-5), (lhs - rhs).abs().max()

def main():
    results, spectra = {}, []
    for label, rev in CHECKPOINTS.items():
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=rev, dtype=torch.float32, use_safetensors=True).eval()
        with torch.no_grad():
            check_fold(model)
            for group, name, M, r_max in maps(model):
                s, e = entropies(M, r_max)
                results[label, group, name] = e
                spectra += [dict(checkpoint=label, group=group, name=name, k=k + 1, s=v) for k, v in enumerate(s.tolist())]
        del model
    print("LayerNorm folding identity verified on real weights: ok\n")

    keys = [(g, nm) for (lab, g, nm) in results if lab == "final"]
    print(f"{'group':8} {'map':8} {'r_max':>5}  {'S/ln r  final':>13} {'step0':>6} {'change':>7}   "
          f"{'e^S final':>9} {'step0':>6}   {'p1 final':>8}")
    for g, nm in keys:
        f, z = results["final", g, nm], results["step0", g, nm]
        print(f"{g:8} {nm:8} {f['r_max']:>5}  {f['S_norm']:>13.3f} {z['S_norm']:>6.3f} {f['S_norm'] - z['S_norm']:>+7.3f}   "
              f"{f['eff_rank']:>9.1f} {z['eff_rank']:>6.1f}   {f['p1']:>8.3f}")

    print("\nBy group (mean S/ln r_max):")
    for g in dict.fromkeys(g for g, _ in keys):
        names = [nm for gg, nm in keys if gg == g]
        mf = sum(results["final", g, nm]["S_norm"] for nm in names) / len(names)
        mz = sum(results["step0", g, nm]["S_norm"] for nm in names) / len(names)
        print(f"  {g:8} n={len(names):2}   final {mf:.3f}   step0 {mz:.3f}   change {mf - mz:+.3f}")

    order = sorted(keys, key=lambda k: results["final", k[0], k[1]]["S_norm"] - results["step0", k[0], k[1]]["S_norm"])
    print("\nMost ordered by training (largest entropy drop):  "
          + ",  ".join(f"{g} {nm} {results['final', g, nm]['S_norm'] - results['step0', g, nm]['S_norm']:+.3f}" for g, nm in order[:6]))
    print("Least ordered / gained entropy:                   "
          + ",  ".join(f"{g} {nm} {results['final', g, nm]['S_norm'] - results['step0', g, nm]['S_norm']:+.3f}" for g, nm in order[-4:]))

    os.makedirs("results", exist_ok=True)
    with open("results/spectral_atlas.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "map", "r_max"] + [f"{m}_{lab}" for lab in CHECKPOINTS for m in ("S_norm", "eff_rank", "S2", "p1")])
        for g, nm in keys:
            w.writerow([g, nm, results["final", g, nm]["r_max"]]
                       + [round(results[lab, g, nm][m], 5) for lab in CHECKPOINTS for m in ("S_norm", "eff_rank", "S2", "p1")])
    with open("results/spectral_atlas_spectra.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=spectra[0].keys())
        w.writeheader()
        w.writerows(spectra)
    print("\nwrote results/spectral_atlas.csv and results/spectral_atlas_spectra.csv")


if __name__ == "__main__":
    main()
