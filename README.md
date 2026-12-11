# Analysing Structure of Model Weights

Exploring the structure of trained neural network weights, starting with
[EleutherAI/pythia-14m](https://huggingface.co/EleutherAI/pythia-14m) (final checkpoint, CPU, float32).

## Setup

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python inspect_pythia.py
```

The model (28 MB, safetensors) downloads to the Hugging Face cache on first run.

## Scripts

Run in this order; each builds on the previous one.

| Script | Question | Finding |
|---|---|---|
| `inspect_pythia.py` | What does one real weight matrix do in a forward pass? | Block 1's `mlp.dense_h_to_4h` reproduced by hand as `W @ x + b` (max error 8e-7); its spectrum. |
| `compare_capitals.py` | Does the model link France with Paris? | Weakly: `' Paris'` ranks 271, but swapping France→Italy shifts the Paris-vs-Rome gap by −2.0. |
| `controls_capitals.py` | Is it about "capital", and does it hold beyond two countries? | Holds for all 105 pairs of 15 countries, but just as strongly without the word "capital": it's a country↔city association. |
| `direct_path.py` | Is it in `embed_in` × `lm_head` alone? | No: at chance level. |
| `logit_lens.py` | At which block does the right capital become readable? | Block 4 onward, at the last position. |
| `ablate_attention.py` | Which components carry it? | Attention in blocks 4–6; MLPs barely matter. |
| `ablate_heads.py` | Which heads? | Mainly head 6.3 (attends ~100% to the country) and 4.0. |
| `ov_circuit.py` | Which weight directions? | Head 6.3's OV circuit (`W_O @ W_V`, rank 32) explains its effect exactly; the effect is spread over ~10 singular directions. |
| `step0_compare.py` | Was head 6.3 like this before training? | No: at `step0` it attends evenly and has no effect; training shrank its weights, halved its effective rank (25.5 → 12.9) and replaced its main directions. |
| `trajectory.py` | When does it form? `python trajectory.py BLOCK HEAD` over 29 checkpoints → `results/trajectory_BLOCK.HEAD.csv` | Head 6.3: attention to the country by step 1,000, capital effect by 2,000–4,000; dominates until ~56,000, then shrinks sharply at 62,000–66,000. Head 4.0: attends to the country at the same time, fades as 6.3 dominates, then partly takes over after 6.3 shrinks; its OV spreads out (effective rank 24.7 → 28.8) while 6.3's concentrates (25.5 → 12.9). |
| `spectral_atlas.py` | What is the overall structure of the learned maps? Entanglement entropy of every gauge-invariant map (head OV/QK, MLP, embedding, unembedding; LayerNorm γ folded in), final vs `step0` → `results/spectral_atlas*.csv` | The unembedding orders most (effective rank 127 → 41; its top direction, 36% of the energy, is a token-frequency prior) while the input embedding stays near isotropic; block 1 heads have the lowest-rank OV circuits; many late heads' OV spread out beyond random, with 6.3 the exception; MLPs order their inputs more than their outputs. |
| `atlas_trajectory.py` | When does each map become ordered? The atlas over the 29 checkpoints → `results/atlas_trajectory.csv` | Order of appearance: the unembedding's token-frequency direction and the QK circuits by step 512, OV circuits around 3,000, MLPs from 8,000 onward; the 62,000–66,000 event is specific to head 6.3, not model-wide. |
| `fetch_pile.py`, `importance.py` | Do the ordered components matter on real text? Mean-ablate each head and MLP on 256 Pile passages (run `fetch_pile.py` first; data in `data/`, not committed) → `results/importance.csv` | MLPs matter most (MLP 1: +4.6 nats on a 4.15 baseline); head importance falls with depth; head 6.3 is the least important head on average despite carrying the capital effect; entropy does not predict importance once depth is controlled for (partial Spearman +0.06 OV, −0.10 QK). |
| `direction_ablation.py` | Is the entanglement spectrum an importance spectrum? Mean-ablate single singular directions and top/random/bottom blocks of head 1.2's OV, block 1's MLP input and the unembedding on Pile text → `results/direction_ablation.csv` | Yes for head 1.2 OV (Spearman +0.92; the top direction carries 78% of the head's effect, the bottom 16 about 1%) and MLP 1 input (+0.85); no for the unembedding (+0.18): some of its smallest directions matter more than directions 2–12. |

Blocks are numbered 1–6 and heads 0–3 (head 6.3 = `gpt_neox.layers[5]`, head 3).
