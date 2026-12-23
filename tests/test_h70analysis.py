"""Tests for the scores and the statistics of Phase 6, on simulated people.

The tests at the end load the real models. They need the versions in
requirements-h70.txt and about 3 GB of models:

    RUN_HEAVY_TESTS=1 pytest tests/test_h70analysis.py -k real_model
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from thesis_project.h70 import prediction
from thesis_project.h70.analysis import (
    Settings,
    analysed,
    closeness_model,
    group_table,
    main_test,
    picture_table,
    robustness_table,
    sample_table,
    score_table,
    svf_table,
    turned_round,
)
from thesis_project.h70.loader import H70FileError, h70Data
from thesis_project.h70.scores import (
    SVF_MEASURES,
    ModelMock,
    closeness,
    count_words,
    graded,
    load_embedder,
    score_animals,
)
from thesis_project.scoring.graded_scorer import compute_cosine_similarity
from thesis_project.preprocessing.data_loader import load_svf_data

COVARIATES = ("female", "edu", "edu_le12", "age")
WORD = "similarity_word_tallberg_M"
SETTINGS = Settings("tallberg", "included", COVARIATES, ("M",), 30)
SVF_CFG = {"svf": {"cluster_threshold": 0.45, "frequency_source": "wordfreq"}}


def simulated_people(n: int, seed: int = 1) -> pd.DataFrame:
    """People whose scores are unrelated to each other. MoCA is around 22, far from 30."""
    rng = np.random.default_rng(seed)
    edu = rng.integers(6, 21, n)
    people = pd.DataFrame({
        "mmse": rng.normal(26, 1, n), "moca": rng.normal(22, 1.5, n),
        "female": rng.integers(0, 2, n), "edu": edu, "edu_le12": (edu <= 12) * 1.0,
        "age": rng.uniform(70, 86, n), "bnt_score": rng.integers(15, 31, n),
        "dont_knows": rng.integers(0, 6, n), "wrong_tallberg": rng.integers(0, 8, n),
        "wrong_exact": rng.integers(0, 12, n), "correct_exact": rng.integers(10, 28, n),
        "correct_tallberg": rng.integers(15, 31, n), "svf_score": rng.integers(5, 25, n),
        "svf_switches": rng.integers(0, 12, n), **{m: rng.normal(5, 1, n) for m in SVF_MEASURES},
        **{f"closeness_{kind}_{scoring}_{model}": rng.normal(0, 0.1, n)
           for kind in ("word", "whole", "short") for scoring in ("tallberg", "exact")
           for model in ("M", "A", "B")},
    }, index=range(2, n + 2))
    return people.assign(moca_plus_point=(people["moca"] + people["edu_le12"]).clip(upper=30))


def simulated_answers(people: pd.DataFrame, seed: int = 2) -> pd.DataFrame:
    """For each person, their number of wrong answers, each to a random picture."""
    rng = np.random.default_rng(seed)
    rows = np.repeat(people.index, people["wrong_tallberg"])
    return pd.DataFrame({"row": rows, "picture": rng.integers(0, 30, len(rows)),
                         WORD: rng.uniform(0, 1, len(rows)), "status_tallberg": "wrong"})


def closeness_row(table: pd.DataFrame) -> pd.Series:
    return table.set_index("term").loc["closeness"]


# ── Scores, by hand ──

def test_closeness_by_hand():
    """Picture p has a mean similarity of 0.4 and picture q of 0.6; person 4 has no wrong answer."""
    answers = pd.DataFrame({
        "row": [2, 2, 3, 3, 4, 4],
        "picture": ["p", "q", "p", "q", "p", "q"],
        WORD: [0.6, 0.9, 0.2, 0.3, np.nan, np.nan],
    })
    assert closeness(answers, WORD).to_dict() == pytest.approx({2: 0.25, 3: -0.25, 4: 0.0})


def test_graded_by_hand():
    answers = pd.DataFrame({
        "row": [2, 2, 2, 2],
        "status_tallberg": ["correct", "wrong", "dont_know", "no_answer"],
        WORD: [np.nan, 0.6, np.nan, np.nan],
    })
    assert graded(answers, "tallberg", "M").loc[2] == pytest.approx((1 + 0.6) / 4)


# ── Main test ──

def test_built_in_effect_is_found():
    """0.4 MoCA points per standard deviation of closeness, 5,000 people."""
    people = simulated_people(5000)
    score = people["closeness_word_tallberg_M"]
    people["moca"] += 0.4 * (score - score.mean()) / score.std()
    row = closeness_row(closeness_model(people, covariates=COVARIATES, ordinary="bnt_score",
                                 closeness="closeness_word_tallberg_M"))
    assert abs(row["estimate"] - 0.4) < 3 * row["se"]
    assert row["p"] < 0.001 and row["n"] == 5000


def test_dont_knows_do_not_leak_into_closeness():
    """MoCA depends on don't-knows only, and people with many of them have fewer wrong answers."""
    people = simulated_people(2000)
    people["wrong_tallberg"] = np.random.default_rng(3).binomial(12 - 2 * people["dont_knows"], 0.5)
    people["moca"] -= 0.8 * people["dont_knows"]
    people["closeness"] = closeness(simulated_answers(people), WORD).reindex(
        people.index, fill_value=0.0)
    table = closeness_model(people, covariates=COVARIATES, ordinary="bnt_score",
                            closeness="closeness").set_index("term")
    assert abs(table.loc["closeness", "estimate"]) < min(0.1, 3 * table.loc["closeness", "se"])
    assert table.loc["dont_knows", "p"] < 0.001


def test_table_has_one_row_per_term():
    """Added R² and the detectable effect are checked against plain least squares."""
    people = simulated_people(200)
    table = closeness_model(people, covariates=COVARIATES, ordinary="bnt_score",
                            closeness="closeness_word_tallberg_M")
    assert table["term"].tolist() == ["intercept", *COVARIATES, "bnt_score", "dont_knows",
                                      "closeness"]

    def r2(columns):
        x = np.column_stack([np.ones(200), people[columns]])
        fitted = x @ np.linalg.lstsq(x, people["moca"], rcond=None)[0]
        return 1 - ((people["moca"] - fitted) ** 2).sum() / (
            (people["moca"] - people["moca"].mean()) ** 2).sum()

    without = [*COVARIATES, "bnt_score", "dont_knows"]
    row = closeness_row(table)
    assert row["delta_r2"] == pytest.approx(r2([*without, "closeness_word_tallberg_M"]) - r2(without))
    assert row["smallest_detectable"] == pytest.approx(2.8 * row["se"])
    assert table["delta_r2"].notna().sum() == 1


def test_education_point_makes_no_difference_away_from_the_maximum():
    people = simulated_people(300)
    assert people["moca_plus_point"].max() < 30
    estimates = [
        closeness_row(closeness_model(people, outcome=outcome, covariates=COVARIATES, ordinary="bnt_score",
                               closeness="closeness_word_tallberg_M"))["estimate"]
        for outcome in ("moca", "moca_plus_point")
    ]
    assert estimates[0] == pytest.approx(estimates[1], abs=1e-8)


def test_covariate_without_variation_is_dropped():
    people = simulated_people(100).assign(female=1)
    arguments = {"ordinary": "bnt_score", "closeness": "closeness_word_tallberg_M"}
    table = closeness_model(people, covariates=COVARIATES, **arguments).set_index("term")
    assert table["estimate"].isna().to_dict()["female"] and table["estimate"].isna().sum() == 1
    rest = closeness_model(people, covariates=COVARIATES[1:], **arguments)
    assert table.loc["closeness", "estimate"] == pytest.approx(closeness_row(rest)["estimate"])


def test_only_complete_people_count_and_too_few_give_no_estimate():
    people = simulated_people(40)
    people.loc[people.index[:5], "moca"] = np.nan
    arguments = {"covariates": COVARIATES, "ordinary": "bnt_score",
                 "closeness": "closeness_word_tallberg_M"}
    assert closeness_row(closeness_model(people, **arguments))["n"] == 35
    people.loc[people.index[5:15], "edu"] = np.nan
    table = closeness_model(people, **arguments)
    assert table["estimate"].isna().all() and (table["n"] == 25).all()


# ── Robustness ──

def test_turned_round_finds_an_effect_and_clusters_by_person():
    people = simulated_people(1500)
    answers = simulated_answers(people)
    z = ((people["moca"] - people["moca"].mean()) / people["moca"].std()).to_dict()
    answers[WORD] += 0.05 * answers["row"].map(z)
    arguments = {"covariates": COVARIATES, "ordinary": "bnt_score", "similarity": WORD}
    result = turned_round(answers, people, **arguments)
    assert abs(result["estimate"] - 0.05) < 3 * result["se"] and result["p"] < 0.001
    assert result["n"] == (people["wrong_tallberg"] > 0).sum()
    assert result["n_answers"] == len(answers)
    # The same answers three times over add no information, so the standard error must not shrink.
    threefold = turned_round(pd.concat([answers] * 3, ignore_index=True), people, **arguments)
    assert threefold["se"] == pytest.approx(result["se"], rel=0.02)


def test_robustness_table_changes_one_thing_per_row():
    people = simulated_people(200)
    people = people.drop(columns=[c for c in people if c.endswith("_B")])  # model B was not run
    settings = Settings("tallberg", "included", COVARIATES, ("M", "A"), 30)
    table = robustness_table(simulated_answers(people), people, settings, ["M", "A", "B"])
    assert table["id"].tolist() == [f"R{i}" for i in range(1, 13)]
    main = {"covariates": COVARIATES, "ordinary": "bnt_score",
            "closeness": "closeness_word_tallberg_M"}

    def z(column):
        return (people[column] - people[column].mean()) / people[column].std()

    expected = {
        "R1": (people, {"closeness": "closeness_whole_tallberg_M"}),
        "R2": (people, {"outcome": "mmse"}),
        "R3": (people.assign(moca=(z("mmse") + z("moca")) / 2), {}),
        "R4": (people, {"outcome": "moca_plus_point"}),
        "R5": (people, {"covariates": ["female", "edu"]}),
        "R6": (people, {"ordinary": "correct_tallberg"}),
        "R7": (people, {"closeness": "closeness_short_tallberg_M"}),
        "R8": (people[people["wrong_tallberg"] > 0], {}),
        "R10": (people, {"closeness": "closeness_word_tallberg_A"}),
        "R12": (people, {"ordinary": "correct_exact", "closeness": "closeness_word_exact_M"}),
    }
    rows = table.set_index("id")
    for name, (sample, change) in expected.items():
        want = closeness_row(closeness_model(sample, **{**main, **change}))
        assert rows.loc[name, "estimate"] == pytest.approx(want["estimate"]), name
        assert rows.loc[name, "n"] == want["n"], name
    assert rows.loc["R11", "note"] == "model not run" and pd.isna(rows.loc["R11", "estimate"])


@pytest.mark.parametrize("scoring, other", [("tallberg", "exact"), ("exact", "tallberg")])
def test_r12_is_the_main_test_of_the_other_setting(scoring, other):
    people = simulated_people(200)
    answers = simulated_answers(people).assign(similarity_word_exact_M=lambda a: a[WORD])
    table = robustness_table(answers, people, Settings(scoring, "included", COVARIATES, ("M",), 30),
                             ["M"]).set_index("id")
    want = closeness_row(main_test(people, Settings(other, "included", COVARIATES, ("M",), 30)))
    for column in ("estimate", "se", "p", "n", "delta_r2"):
        assert table.loc["R12", column] == pytest.approx(want[column])


# ── Secondary analyses and descriptions (D8) ──

def test_animals_by_hand():
    """Random vectors are never alike, so only the repeated word forms a cluster."""
    scores = score_animals({2: ["ko", "ko", "gris"], 3: ["ko"], 4: []}, ModelMock("M"), SVF_CFG)
    assert scores.loc[2, ["total_words", "unique_words", "repetitions"]].tolist() == [3, 2, 1]
    assert scores.loc[2, ["mean_cluster_size", "switch_count"]].tolist() == [1.5, 1]
    assert scores.loc[3, "switch_count"] == 0
    assert scores.loc[4, "total_words"] == 0 and scores.loc[4, SVF_MEASURES].isna().all()


def test_svf_table_finds_a_built_in_effect():
    people = simulated_people(1000)
    score = people["switch_count"]
    people["moca"] += 0.5 * (score - score.mean()) / score.std()
    table = svf_table(people, SETTINGS).set_index("measure")
    assert table.index.tolist() == SVF_MEASURES
    row = table.loc["switch_count"]
    assert abs(row["estimate"] - 0.5) < 3 * row["se"] and row["p_holm"] < 0.001
    # Holm: the smallest of four p values times 4, the next times 3, and never decreasing.
    p = table["p"].sort_values()
    expected = (p * [4, 3, 2, 1]).cummax().clip(upper=1)
    assert table["p_holm"][p.index].tolist() == pytest.approx(expected.tolist())


def test_sample_table_adds_up():
    people = simulated_people(100)
    people.loc[people.index[:3], "moca"] = np.nan
    people.loc[people.index[2:9], ["edu", "edu_le12"]] = np.nan  # one of them has no MoCA either
    bnt = {row: [] for row in people.index[:-10]}  # the last ten have no usable BNT
    people.loc[people.index[-10:], "dont_knows"] = np.nan
    issues = pd.DataFrame([("BNT", "not 30 answers", 4), ("BNT", "all 30 answers are NA", 6)],
                          columns=["column", "problem", "n"])
    names = {"bnt": "BNT", "moca": "MOCA", "edu": "EDU", "sex": "SEX"}
    table = sample_table(h70Data(people, bnt, {}, issues), people, SETTINGS, names)
    n = table.set_index("what")["n"]
    assert n["left out: no usable MOCA"] == 3 and n["left out: no usable EDU"] == 6
    assert n["people read"] - n[n.index.str.startswith("left out")].sum() == 81
    assert n["analysed in the main test"] == 81 == len(analysed(people, SETTINGS))
    assert closeness_row(main_test(people, SETTINGS))["n"] == 81


def test_score_table_describes_the_people_analysed():
    people = simulated_people(60)
    people.loc[people.index[:10], "moca"] = np.nan
    people.loc[people.index[10:15], "mmse"] = np.nan
    row = score_table(people, SETTINGS).set_index("score").loc["dont_knows"]
    rest = people.iloc[10:]
    assert (row["n"], row["n_moca"], row["n_mmse"]) == (50, 50, 45)
    assert row["mean"] == pytest.approx(rest["dont_knows"].mean())
    ranks = rest[["dont_knows", "moca"]].rank()
    assert row["spearman_moca"] == pytest.approx(np.corrcoef(ranks.T)[0, 1])


def test_picture_table_by_hand():
    answers = pd.DataFrame({
        "row": [2, 3, 4, 2, 3, 4], "picture": ["p", "p", "p", "q", "q", "q"],
        "status_tallberg": ["correct", "wrong", "no_answer", "correct", "correct", "dont_know"],
        "status_exact": ["wrong", "wrong", "no_answer", "correct", "correct", "dont_know"],
        "similarity_word_tallberg_M": [np.nan, 0.2, np.nan, np.nan, np.nan, np.nan],
        "similarity_word_exact_M": [0.8, 0.2, np.nan, np.nan, np.nan, np.nan],
    })
    table = picture_table(answers, ["M"], ["q", "p"]).set_index("picture")
    assert table.index.tolist() == ["q", "p"]
    p = table.loc["p"]
    assert p[["n", "correct_tallberg", "correct_exact", "dont_know", "wrong_tallberg",
              "wrong_exact"]].tolist() == [3, 1, 0, 1, 1, 2]
    assert p["similarity_tallberg_M"] == 0.2 and p["similarity_exact_M"] == 0.5
    assert pd.isna(table.loc["q", "similarity_exact_M"])


def test_group_table_gives_the_numbers_of_the_thesis():
    """Kruskal-Wallis and Cohen's d for different animals, on the public synthetic SVF file."""
    records = load_svf_data(Path(__file__).resolve().parents[1] / "data" / "xlsx"
                            / "sweSVF-syntheticData_v3.xlsx")
    people = simulated_people(len(records)).assign(graded_tallberg=1.0, graded_exact=1.0)
    people["diagnosis"] = [r["diagnosis"] for r in records]
    words = count_words(dict(zip(people.index, (r["responses"] for r in records))))
    row = group_table(people.join(words), SETTINGS, small=5).set_index("score").loc["unique_words"]
    assert row["kw_H"] == pytest.approx(82.770668, abs=1e-5)
    assert row["d_HC_vs_AD"] == pytest.approx(7.050766, abs=1e-5)
    assert (row["n_HC"], row["mean_HC"]) == (28, pytest.approx(20.857143, abs=1e-5))


def test_group_table_needs_a_diagnosis():
    assert group_table(simulated_people(40), SETTINGS, small=5) is None



# ── Prediction (D8) ──

def test_feature_sets_build_on_each_other():
    sets = prediction.feature_sets(SETTINGS)
    assert sets["A"] == list(COVARIATES)
    assert sets["B"] == [*sets["A"], "bnt_score", "svf_score"]
    assert sets["C"] == [*sets["B"], "dont_knows", "closeness_word_tallberg_M", *SVF_MEASURES]
    exact = prediction.feature_sets(Settings("exact", "included", COVARIATES, ("M",), 30))
    assert "correct_exact" in exact["B"] and "closeness_word_exact_M" in exact["C"]


def test_prediction_errors_are_those_of_ten_repeats():
    """The same numbers from scikit-learn's own cross-validation, one repeat at a time."""
    assert (prediction.FOLDS, prediction.REPEATS, prediction.BOOTSTRAPS) == (5, 10, 1000)
    people = simulated_people(60)
    x, y = people[["bnt_score", "age"]].to_numpy(float), people["moca"].to_numpy()
    folds = list(RepeatedKFold(n_splits=5, n_repeats=10, random_state=42).split(y))
    estimator, grid = prediction.METHODS["Ridge"]
    tuned = GridSearchCV(make_pipeline(StandardScaler(), estimator), grid,
                         cv=KFold(3, shuffle=True, random_state=42),
                         scoring="neg_mean_absolute_error")

    def errors(model):
        return np.mean([np.abs(y - cross_val_predict(model, x, y, cv=folds[i:i + 5]))
                        for i in range(0, 50, 5)], axis=0)

    assert prediction.held_out_errors(x, y, "Ridge", folds, 42) == pytest.approx(errors(tuned))
    assert prediction.training_mean_errors(y, folds) == pytest.approx(errors(DummyRegressor()))


@pytest.mark.parametrize("effect", [0, 2])
def test_prediction_gains_only_from_a_built_in_effect(monkeypatch, effect):
    monkeypatch.setattr(prediction, "REPEATS", 1)
    people = simulated_people(200)
    score = people["closeness_word_tallberg_M"]
    people["moca"] += effect * (score - score.mean()) / score.std()
    people.loc[people.index[:20], "mean_cluster_size"] = np.nan  # left out of A and B as well
    table = prediction.prediction_table(people, SETTINGS, seed=42)
    assert set(table["n"]) == {180} and len(table) == 12
    moca = table[table["outcome"] == "moca"].set_index(["method", "features"])
    for method in prediction.METHODS:
        b, c = moca.loc[(method, "B")], moca.loc[(method, "C")]
        assert c["c_minus_b"] == pytest.approx(c["mae"] - b["mae"])
        assert c["ci_low"] < c["c_minus_b"] < c["ci_high"]
        assert (c["ci_high"] < 0) == (effect > 0)


def test_noise_is_not_predicted():
    """Over ten samples of noise, the error may not be below that of the training mean.

    It would be if the held-out people were used for fitting, scaling or tuning.
    """
    gains = []
    for seed in range(10):
        people = simulated_people(100, seed=seed)
        x = people[prediction.feature_sets(SETTINGS)["C"]].to_numpy(float)
        y = people["moca"].to_numpy()
        folds = list(KFold(5, shuffle=True, random_state=1).split(y))
        errors = prediction.held_out_errors(x, y, "Ridge", folds, 1)
        gains.append(errors.mean() - prediction.training_mean_errors(y, folds).mean())
    assert np.mean(gains) > -0.01


# ── The real models (section 10), only with RUN_HEAVY_TESTS=1 ──

HEAVY = pytest.mark.skipif(os.environ.get("RUN_HEAVY_TESTS") != "1",
                           reason="Heavy test, set RUN_HEAVY_TESTS=1 to run.")
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "h70.yaml"
MODELS = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["models"]
THESIS = {  # Swedish SBERT in the thesis
    ("racket", "tennisracket"): 0.9009, ("bäver", "utter"): 0.8889, ("jordglob", "glob"): 0.8919,
    ("pelikan", "fågel"): 0.7623, ("helikopter", "flygplan"): 0.7125, ("kamel", "häst"): 0.6145,
    ("vulkan", "berg"): 0.5725, ("kamel", "dromedar"): 0.4219,
}


@HEAVY
@pytest.mark.parametrize("model", MODELS, ids=lambda model: model["label"])
def test_real_model_loads_as_pinned(model):
    embedder = load_embedder(model, mock=False)
    assert {str(weights.dtype) for weights in embedder.model.parameters()} == {"torch.float32"}
    # The input text is the prefix, once, and the word: the model adds no prompt of its own.
    ours = embedder.embed("noshörning")
    directly = embedder.model.encode(model.get("prefix", "") + "noshörning", prompt="")
    assert compute_cosine_similarity(ours, directly) == pytest.approx(1, abs=1e-6)
    near, far = embedder.embed("flodhäst"), embedder.embed("stol")
    assert compute_cosine_similarity(ours, near) > compute_cosine_similarity(ours, far) + 0.1
    with pytest.raises(H70FileError):  # so the revision in the config is really used
        load_embedder({**model, "revision": "0" * 40}, mock=False)


@HEAVY
def test_real_model_gives_the_similarities_of_the_thesis():
    embedder = load_embedder(MODELS[0], mock=False)
    ours = {pair: compute_cosine_similarity(*map(embedder.embed, pair)) for pair in THESIS}
    print(*(f"{target:11} {answer:13} thesis {THESIS[target, answer]:.4f}  here {value:.4f}"
            for (target, answer), value in ours.items()), sep="\n")
    assert ours == pytest.approx(THESIS, abs=0.002)
