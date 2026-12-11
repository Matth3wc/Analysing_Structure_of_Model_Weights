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
| `trajectory.py` | When does it form? (29 checkpoints → `results/trajectory.csv`) | Attention to the country appears by step 1,000, the capital effect by 2,000–4,000; head 6.3 dominates until ~56,000, then shrinks sharply at 62,000–66,000 while other heads take over part of the effect. |

Blocks are numbered 1–6 and heads 0–3 (head 6.3 = `gpt_neox.layers[5]`, head 3).
