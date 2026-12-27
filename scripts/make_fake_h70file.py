"""make_fake_h70file.py: a file in the exact H70 layout, made from public material.

Every fake person gets the BNT answers of a random participant in the synthetic
BNT file and the animals of a random participant in the synthetic SVF file, some
of them with spoken filler added. MMSE, MoCA, sex, education and age are random
and unrelated to the answers. The delivered scores are the pipeline's own counts, give or
take 1. Nothing here comes from H70.

Usage:
    python scripts/make_fake_h70file.py --n 200 --seed 42 --out fake_h70.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from thesis_project.h70.answers import AnswerRules
from thesis_project.preprocessing.data_loader import load_bnt_data, load_svf_data

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "h70.yaml"
HEADER = ('LOPNR,"MMSE","MOCA","SEX","EDU","AGE","svf_score","bnt_score","svf_switches",'
          '"PROBNR","BNT","SVF"')
SHARE_NA, SHARE_FILLER = 0.03, 0.10


def spoken(answer: str, earlier: str, rng: np.random.Generator) -> str:
    """The answer as it might be said aloud: mostly unchanged, sometimes with filler, or NA."""
    draw = rng.random()
    if draw < SHARE_NA:
        return "NA"
    if draw < SHARE_NA + SHARE_FILLER / 2:
        return f"det är en {answer.removeprefix('en ').removeprefix('ett ')} tror jag"
    if draw < SHARE_NA + SHARE_FILLER:
        return f"{earlier} nej {answer}"
    return answer


def no_commas(text) -> str:
    return " ".join(str(text).replace(",", " ").split())


def fake_people(n: int, seed: int):
    """Yield one row per fake person, in the column order of HEADER."""
    rng = np.random.default_rng(seed)
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    rules = AnswerRules(cfg)
    items, _ = load_bnt_data()
    pictures = cfg["bnt"]["pictures"]
    if items["gold"].tolist() != pictures:
        raise SystemExit("the synthetic BNT file does not have the picture order of the config")
    bnt = [items[user].map(no_commas).tolist() for user in items.columns.drop("gold")]
    svf = [[no_commas(w) for w in person["responses"]] for person in load_svf_data()]

    def score(mean: float, sd: float, low: int) -> int:
        return int(np.clip(round(rng.normal(mean, sd)), low, 30))

    for i in range(n):
        own, other = bnt[rng.integers(len(bnt))], bnt[rng.integers(len(bnt))]
        answers = [spoken(a, b, rng) for a, b in zip(own, other)]
        words = svf[rng.integers(len(svf))]
        correct = sum(rules.classify(a, p).status == "correct" for a, p in zip(answers, pictures))
        yield [
            90001 + i,
            f"{score(27.5, 2, 15)}.0",
            str(score(24.5, 3, 8)),
            str(rng.integers(1, 3)),
            str(rng.integers(6, 21)),
            f"{rng.uniform(70, 86):.1f}",
            str(max(0, len(set(words)) + rng.integers(-1, 2))),
            str(np.clip(correct + rng.integers(-1, 2), 0, 30)),
            str(rng.integers(0, max(1, len(words)))),
            "00-0000-00",
            ", ".join(answers),
            ", ".join(words),
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a fake file in the H70 layout.")
    parser.add_argument("--n", type=int, default=200, help="number of people")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as file:
        file.write(HEADER + "\n")
        writer = csv.writer(file, quoting=csv.QUOTE_NONNUMERIC, lineterminator="\n")
        writer.writerows(fake_people(args.n, args.seed))
    print(f"{args.n} fake people written to {args.out}")


if __name__ == "__main__":
    main()
