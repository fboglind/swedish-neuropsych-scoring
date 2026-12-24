"""Compare the Saga models with Swedish SBERT, as the thesis compared its models.

Only synthetic BNT data and the thesis's human ratings are used, no H70 data.
Answers are cleaned and scored with the thesis's own functions, so the numbers
can be put next to those in the thesis:

1. Graded score per participant over the four diagnosis groups:
   Kruskal-Wallis H and p, and Cohen's d for HC against AD.
2. Spearman's rho with the human ratings of the 200 pairs from SQ3, and the
   difference from Swedish SBERT with a 95% bootstrap interval over the pairs.

Models, revisions and prompts come from configs/h70.yaml. The other thesis
models are added from their saved scores, if those files are there. Swedish
SBERT is scored again, and the script stops if it does not match the thesis.

Needs the versions in requirements-h70.txt:

    python scripts/compare_saga_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kruskal, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bnt_pipeline import compute_similarity_scores, preprocess_responses, save_results  # noqa: E402
from thesis_project.evaluation.sq3_agreement import (  # noqa: E402
    BOOTSTRAP_SEED,
    N_BOOTSTRAP_DEFAULT,
    rater_model_per_category,
    rater_model_spearman,
)
from thesis_project.h70.analysis import cohens_d  # noqa: E402
from thesis_project.h70.scores import load_embedder  # noqa: E402
from thesis_project.preprocessing.data_loader import BNT_PATH, load_bnt_data  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "saga_comparison"
MAIN = "Swedish-SBERT"
OTHER_THESIS_MODELS = ["Harrier-0.6B", "EmbGemma-300M", "Qwen3-0.6B", "mE5-large",
                       "EmbGemma-Scandi-300M", "Qwen3-Scandi-0.6B", "KB-BERT-CLS"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scored = score_models()
    check_against_thesis(scored[MAIN])
    for label in OTHER_THESIS_MODELS:
        path = PROCESSED / f"bnt_scored_results_{label}.csv"
        if path.is_file():
            scored[label] = pd.read_csv(path)

    groups = pd.DataFrame({label: group_result(d) for label, d in scored.items()}).T
    ratings, similarities = rated_pairs(scored)
    human = human_result(ratings, similarities)
    categories = rater_model_per_category(ratings, similarities)

    result = groups.join(human).rename_axis("model").reset_index()
    result.to_csv(OUT / "saga_comparison.csv", index=False)
    categories.to_csv(OUT / "saga_comparison_categories.csv", index=False)
    wide = categories.pivot(index="model_name", columns="category", values="spearman_rho")
    sizes = categories.groupby("category")["n"].first()
    wide = wide.loc[list(scored)].rename(columns=lambda c: f"{c} ({sizes[c]})").rename_axis(None)
    print("\n" + result.round(3).to_string(index=False))
    print("\nRho per error category (number of pairs):\n" + wide.round(2).to_string())
    print(f"\nSaved in {OUT.relative_to(ROOT)}")


def score_models() -> dict[str, pd.DataFrame]:
    """The three H70 models on the synthetic BNT file, through the thesis pipeline."""
    cfg = yaml.safe_load((ROOT / "configs" / "h70.yaml").read_text(encoding="utf-8"))
    responses = preprocess_responses(*load_bnt_data(BNT_PATH))
    scored = {}
    for model in cfg["models"]:
        print(f"\n=== {model['label']}")
        path = OUT / f"bnt_scored_results_{model['label']}.csv"
        save_results(compute_similarity_scores(responses, load_embedder(model, mock=False)), str(path))
        scored[model["label"]] = pd.read_csv(path)
    return scored


def check_against_thesis(ours: pd.DataFrame) -> None:
    path = PROCESSED / f"bnt_scored_results_{MAIN}.csv"
    if not path.is_file():
        print(f"\n{path.name} is missing, so {MAIN} was not checked against the thesis.")
        return
    keys = ["participant_id", "gold"]
    both = ours.merge(pd.read_csv(path), on=keys, suffixes=("", "_thesis"), validate="one_to_one")
    largest = (both["cosine_sim"] - both["cosine_sim_thesis"]).abs().max()
    if len(both) != len(ours) or largest > 0.002:
        sys.exit(f"STOP: {MAIN} does not match the thesis (largest difference {largest:.4f})")
    print(f"\n{MAIN} matches the thesis: largest difference {largest:.1e} over {len(both)} answers")


def group_result(scored: pd.DataFrame) -> dict[str, float]:
    people = scored.groupby(["participant_id", "diagnosis"])["cosine_sim"].mean().reset_index()
    groups = {name: g["cosine_sim"] for name, g in people.groupby("diagnosis")}
    h, p = kruskal(*groups.values())
    return {"kw_H": h, "kw_p": p, "d_HC_vs_AD": cohens_d(groups["HC"], groups["AD"])}


def rated_pairs(scored: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Round 1 of the ratings, as in the thesis, and every model's similarity for the same pairs."""
    [round1] = (PROCESSED / "sq3").glob("sq3_ratings_*_round1.csv")
    ratings = pd.read_csv(round1)
    pairs = pd.read_csv(PROCESSED / "sq3" / "sq3_sampled_pairs.csv")[["pair_id", "target", "response"]]
    similarities = {}
    for label, d in scored.items():
        found = pairs.merge(d, left_on=["target", "response"], right_on=["gold", "raw_response"])
        similarities[label] = found.drop_duplicates("pair_id")[["pair_id", "cosine_sim"]]
    return ratings, similarities


def human_result(ratings: pd.DataFrame, similarities: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """rho per model, and its difference from Swedish SBERT on the same resampled pairs."""
    table = ratings.set_index("pair_id")[["rating"]]
    for label, d in similarities.items():
        table[label] = d.set_index("pair_id")["cosine_sim"]
    if table.isna().any(axis=None):
        sys.exit("STOP: some rated pairs have no similarity")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = [table.iloc[rng.integers(0, len(table), len(table))] for _ in range(N_BOOTSTRAP_DEFAULT)]
    rhos = {label: np.array([spearmanr(s["rating"], s[label])[0] for s in samples])
            for label in similarities}
    rows = {}
    for label, r in rater_model_spearman(ratings, similarities).items():
        rows[label] = {"n_pairs": r.n, "rho": r.spearman_rho, "rho_low": r.ci_low, "rho_high": r.ci_high}
        if label != MAIN:
            low, high = np.percentile(rhos[label] - rhos[MAIN], [2.5, 97.5])
            rows[label] |= {"diff_from_sbert": table["rating"].corr(table[label], method="spearman")
                            - table["rating"].corr(table[MAIN], method="spearman"),
                            "diff_low": low, "diff_high": high}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    main()
