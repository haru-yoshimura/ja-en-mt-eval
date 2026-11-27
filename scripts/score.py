"""Score translations with BLEU, chrF (sacrebleu) and optionally COMET.

Japanese targets are scored with character-level BLEU tokenization (or MeCab if installed),
because Japanese has no spaces.
Output: results/scores.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import sacrebleu


def load(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def ja_tokenizer():
    try:
        import MeCab  # noqa: F401  (pip install mecab-python3 ipadic)
        return "ja-mecab"
    except Exception:
        return "char"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comet", action="store_true", help="also compute COMET (Unbabel/wmt22-comet-da, needs GPU)")
    args = p.parse_args()

    files = sorted(Path("results").glob("hyp_*_*.jsonl"))
    comet = None
    if args.comet:
        from comet import download_model, load_from_checkpoint
        comet = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))

    rows = []
    for f in files:
        system, direction = f.stem[len("hyp_"):].rsplit("_", 1)
        data = load(f)
        hyps, refs = [d["hyp"] for d in data], [d["ref"] for d in data]
        tok = ja_tokenizer() if direction.endswith("-ja") else "13a"
        row = {"system": system, "direction": direction, "n": len(data),
               "BLEU": round(sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok).score, 2),
               "chrF": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2), "bleu_tokenize": tok}
        if comet:
            out = comet.predict([{"src": d["src"], "mt": d["hyp"], "ref": d["ref"]} for d in data],
                                batch_size=32, gpus=1, progress_bar=False)
            row["COMET"] = round(out.system_score, 4)
            for d, s in zip(data, out.scores):
                d["comet"] = s
            with f.open("w", encoding="utf-8") as fh:  # keep sentence-level COMET for error analysis
                for d in data:
                    fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        rows.append(row)
        print(row)

    df = pd.DataFrame(rows).sort_values(["direction", "system"])
    df.to_csv("results/scores.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
