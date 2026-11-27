"""After filling in the MQM sheet: un-blind it, total the penalties per system, and compare with metrics.

MQM penalty per error: minor = 1, major = 5, critical = 10 (write them in the MQM_penalty column,
or let this script compute them from the "errors" column: entries like "accuracy/mistranslation:major:..." ).
Output: results/mqm_summary_<direction>.csv
"""
import argparse
from pathlib import Path

import pandas as pd

WEIGHT = {"minor": 1, "major": 5, "critical": 10}


def penalty(errors: str) -> int:
    total = 0
    for e in str(errors).split(";"):
        parts = [x.strip().lower() for x in e.split(":")]
        if len(parts) >= 2 and parts[1] in WEIGHT:
            total += WEIGHT[parts[1]]
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", default="en-ja", choices=["en-ja", "ja-en"])
    args = p.parse_args()

    sheet = pd.read_csv(f"results/mqm_sheet_{args.direction}.csv", keep_default_na=False)
    key = pd.read_csv(f"results/mqm_key_{args.direction}.csv")
    df = sheet.merge(key, on=["item", "label"])
    col = "errors (category:severity:span; ...)"
    df["penalty"] = [int(p) if str(p).strip() else penalty(e) for p, e in zip(df["MQM_penalty"], df[col])]
    summary = df.groupby("system").agg(items=("item", "count"), MQM_penalty_per_item=("penalty", "mean"))
    summary["MQM_penalty_per_item"] = summary["MQM_penalty_per_item"].round(2)

    scores = Path("results/scores.csv")
    if scores.exists():
        auto = pd.read_csv(scores)
        auto = auto[auto["direction"] == args.direction].set_index("system").drop(columns=["direction"])
        summary = summary.join(auto, how="left")
    summary.to_csv(f"results/mqm_summary_{args.direction}.csv")
    print(summary)


if __name__ == "__main__":
    main()
