"""Download the first N documents of NeelNanda/pile-10k (a sample of Pythia's training data, the Pile)
via the Hugging Face dataset-viewer API, as plain JSON. Writes data/pile_sample.jsonl (git-ignored)."""
import json
import os
import urllib.request

N, PAGE = 400, 100
URL = "https://datasets-server.huggingface.co/rows?dataset=NeelNanda/pile-10k&config=default&split=train&offset={}&length={}"

os.makedirs("data", exist_ok=True)
docs = []
for offset in range(0, N, PAGE):
    with urllib.request.urlopen(URL.format(offset, PAGE), timeout=60) as r:
        rows = json.load(r)["rows"]
    docs += [{"text": row["row"]["text"], "source": row["row"]["meta"]["pile_set_name"]} for row in rows]
with open("data/pile_sample.jsonl", "w") as f:
    for d in docs:
        f.write(json.dumps(d) + "\n")
print(f"wrote {len(docs)} documents to data/pile_sample.jsonl")
