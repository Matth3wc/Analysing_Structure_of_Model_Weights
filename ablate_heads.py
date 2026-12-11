"""Head-by-head mean-ablation in blocks 4-6, plus where each head looks from the last token.
Each block's attention concatenates 4 heads x 32 dims = 128, then applies attention.dense (128 -> 128).
Ablating head h = replacing its 32-dim slice of dense's INPUT, at the last position, with its mean over the
15 country prompts. Blocks numbered 1-6 (block 4 = gn.layers[3]); heads numbered 0-3."""
import itertools
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REVISION = "EleutherAI/pythia-14m", "main"
TEMPLATES = {"flew-to": "I flew to {} and landed in", "capital": "The capital of {} is"}
PAIRS = [("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"),
         ("Japan", "Tokyo"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("England", "London"),
         ("Greece", "Athens"), ("Ireland", "Dublin"), ("Austria", "Vienna"), ("Poland", "Warsaw"),
         ("Portugal", "Lisbon"), ("China", "Beijing"), ("Sweden", "Stockholm")]
BLOCKS = [4, 5, 6]

tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, clean_up_tokenization_spaces=False)
model = AutoModelForCausalLM.from_pretrained(      # "eager" attention so the model can return attention weights
    MODEL, revision=REVISION, dtype=torch.float32, use_safetensors=True, attn_implementation="eager"
).eval()
V, gn = len(tok), model.gpt_neox
H = model.config.num_attention_heads
dh = model.config.hidden_size // H                 # 32 dims per head
cap_ids = torch.tensor([tok(" " + k).input_ids[0] for _, k in PAIRS])
n = len(PAIRS)

def run(ids, ablate=None, record=None):
    """ablate: {(block, head): mean slice}. record: dict to collect every head's slice at the last position."""
    hooks = []
    for b in BLOCKS:
        def pre(m, args, b=b):
            z = args[0]                            # (1, seq, 128) = 4 heads side by side
            if record is not None:
                for h in range(H):
                    record.setdefault((b, h), []).append(z[0, -1, h * dh:(h + 1) * dh].clone())
            if ablate and any(bb == b for bb, _ in ablate):
                z = z.clone()
                for (bb, h), mean in ablate.items():
                    if bb == b:
                        z[0, -1, h * dh:(h + 1) * dh] = mean
                return (z,) + args[1:]
        hooks.append(gn.layers[b - 1].attention.dense.register_forward_pre_hook(pre))
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    for h in hooks:
        h.remove()
    return out.logits[0, -1, :V], out.attentions

def metrics(S):
    L = S[:, cap_ids]
    D = torch.tensor([(L[i, i] - L[i, j]) - (L[j, i] - L[j, j]) for i, j in itertools.combinations(range(n), 2)])
    hits = ((L - L.mean(0, keepdim=True)).argmax(1) == torch.arange(n)).sum().item()
    return D.mean().item(), hits

for tname, template in TEMPLATES.items():
    all_ids = [tok(template.format(c), return_tensors="pt").input_ids for c, _ in PAIRS]
    cpos = [ids[0].tolist().index(tok(" " + c).input_ids[0]) for ids, (c, _) in zip(all_ids, PAIRS)]
    rec, clean, attn_to_country, attn_argmax = {}, [], {}, {}
    for ids, cp in zip(all_ids, cpos):
        logits, attns = run(ids, record=rec)
        clean.append(logits)
        for b in BLOCKS:
            for h in range(H):
                a = attns[b - 1][0, h, -1]          # attention from the last token to every position
                attn_to_country.setdefault((b, h), []).append(a[cp].item())
                attn_argmax.setdefault((b, h), []).append(int(a.argmax()))
    means = {k: torch.stack(v).mean(0) for k, v in rec.items()}
    d0, hits0 = metrics(torch.stack(clean))
    words = [tok.decode([t]) for t in all_ids[0][0].tolist()]
    print(f"\n[{tname}] {template.format('X')!r}   country at position {cpos[0]}   clean: mean D {d0:+.2f}, {hits0}/{n}")
    print(f"  {'head':8} {'mean D ablated':>14} {'drop':>6} {'own boosted':>11}   {'attn last->country':>18}   most-attended token (France)")
    drops = {}
    for b in BLOCKS:
        for h in range(H):
            S = torch.stack([run(ids, ablate={(b, h): means[b, h]})[0] for ids in all_ids])
            d, hits = metrics(S)
            drops[b, h] = d0 - d
            am = attn_argmax[b, h][0]
            print(f"  {f'{b}.{h}':8} {d:>+14.2f} {d0 - d:>6.2f} {hits:>8}/{n}   "
                  f"{sum(attn_to_country[b, h]) / n:>18.2f}   pos {am} {words[am]!r}")
    top = sorted(drops, key=drops.get, reverse=True)
    for k in (1, 2, 3, 4, 12):
        heads = top[:k]
        S = torch.stack([run(ids, ablate={hd: means[hd] for hd in heads})[0] for ids in all_ids])
        d, hits = metrics(S)
        label = "all 12 heads" if k == 12 else "top " + str(k) + ": " + ", ".join(f"{b}.{h}" for b, h in heads)
        print(f"  ablate {label:38} -> mean D {d:+.2f}, own boosted most {hits}/{n}")
