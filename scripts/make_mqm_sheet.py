"""Build a blind human-evaluation sheet (MQM-style) from system outputs.

Samples N source sentences, shuffles the systems' translations per sentence and hides system names,
so the annotator cannot be biased. A separate key file maps the hidden labels back to systems.

Output:
  results/mqm_sheet_<direction>.csv  - fill in: errors (category/severity/span), score, comment
  results/mqm_key_<direction>.csv    - which system each label is (do not open while annotating)
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", default="en-ja", choices=["en-ja", "ja-en"])
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    files = sorted(Path("results").glob(f"hyp_*_{args.direction}.jsonl"))
    systems = {f.stem[len("hyp_"):].rsplit("_", 1)[0]: {d["id"]: d for d in map(json.loads, f.read_text(encoding="utf-8").splitlines())}
               for f in files}
    common = sorted(set.intersection(*(set(v) for v in systems.values())))
    rng = random.Random(args.seed)
    ids = rng.sample(common, min(args.n, len(common)))

    sheet, key = [], []
    for k, i in enumerate(ids, 1):
        names = list(systems)
        rng.shuffle(names)
        any_rec = systems[names[0]][i]
        for label, name in zip("ABCDEFG", names):
            sheet.append({"item": k, "label": label, "source": any_rec["src"], "reference": any_rec["ref"],
                          "translation": systems[name][i]["hyp"],
                          "errors (category:severity:span; ...)": "", "MQM_penalty": "", "score_0_100": "", "comment": ""})
            key.append({"item": k, "label": label, "system": name, "flores_id": i})

    out = Path("results")
    pd.DataFrame(sheet).to_csv(out / f"mqm_sheet_{args.direction}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(key).to_csv(out / f"mqm_key_{args.direction}.csv", index=False)
    print(f"Wrote {len(ids)} items x {len(systems)} systems to results/mqm_sheet_{args.direction}.csv")


if __name__ == "__main__":
    main()
