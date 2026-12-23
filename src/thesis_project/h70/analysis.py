"""analysis.py: the statistics of Phase 6 (section 5).

The decisions below were fixed before the real file was scored. F is Fredrik, the main author;
D is the supervisor, who runs the pipeline on the platform. Sections and steps refer to the
phase instructions; D1 to D9 are also in docs/phase_6_h70methodology.md.

### D1. Main test

```
MoCA ~ sex + education + education_12_or_less + age + ordinary_score + dont_knows + closeness
```

One row per person, ordinary least squares, HC3 standard errors (robust to unequal spread). The
test is the closeness term, two-sided, alpha = 0.05. Closeness is standardised, so its estimate
is MoCA points per standard deviation.

Closeness is computed like this:

1. For each wrong answer, take the cosine similarity between the answer word and the picture's
   name.
2. Subtract the mean similarity of all wrong answers to that picture, because some pictures
   invite closer errors than others.
3. Average over the person's wrong answers. People without wrong answers get 0.

Why the graded score itself is not tested: once the ordinary score is in the model, the graded
score also carries the number of don't-knows, because they score 0. That test can come out
positive only because people with low MoCA say "vet inte" more often. In a planning simulation
with 200 people where only don't-knows mattered, it did so 83% of the time, and the test above
3%.

Report the estimate, 95% CI, p, added R², N, and the smallest effect the test could detect with
80% power (2.8 times the standard error). Report the same numbers if the result is not
significant.

### D2. What counts as correct

There are two settings:

| `--bnt-scoring` | Correct answers | Ordinary score in D1 |
|---|---|---|
| `tallberg` (default) | the target, a synonym or a narrower word | `bnt_score` from the file |
| `exact` | only the target, as in the thesis | our own exact count |

The setting decides which answers are wrong, and so which answers enter closeness. The ordinary
score follows it, so that both sides of the test use the same definition. Every run reports the
other setting as well (R12).

**`tallberg`** follows the published Swedish norms (Tallberg 2005). Narrower words such as
*tennisracket* for *racket* and *dromedar* for *kamel* are correct. Broader and neighbouring
words are wrong (*glob* for *jordglob*). This matters: of her 111 healthy adults, 56 named the
racket with a narrower word and 55 with the target. Her paper gives rules, not a full list of
accepted words, so the paper should call this scoring "following Tallberg", not "Tallberg's
scoring".

It is a list per picture plus one rule: a compound that ends in the target, with at least three
letters before it, is a narrower word. Definite and plural forms count as the same word. There
is no fuzzy spelling match, because Tallberg counts sound errors as wrong.

**`exact`** is there for comparison with the thesis. Synonyms, narrower words and inflected
forms are wrong and get their similarity. The definition of a correct word is the thesis's, but
the answer cleaning is the new one (D3), so the counts are not identical to the thesis: on the
synthetic file it finds 1,653 correct answers where the thesis found 1,514. Closeness also means
something slightly different here, because a person who prefers narrower words gets more "wrong"
answers.

**Who decides.** D confirms the setting after `check` and before `run`, so without having seen
any result (D9). The question to settle is how `bnt_score` was made. If it accepts words such as
*tennisracket*, keep `tallberg`. If it accepts only the exact word, use `exact`. If nobody
knows, keep the default.

### D3. Long answers

People talk while they name pictures. The answer word is found in four steps:

1. Remove filler words (`stop_words` in the config).
2. Words such as *nej* and *eller* start a new attempt. Only the last attempt with a content
   word counts, because Tallberg scores the final word choice.
3. If that attempt contains a correct word (D2), the answer is correct.
4. Otherwise the answer word is the last content word before the first word in `cut_before`,
   such as a preposition or *som*: *kompass* in "en kompass till en båt".

`answers.py` in section 3 is the exact definition. It was fixed on four fictional rows and
made-up answers, so it will sometimes pick the wrong word in real speech. The review in D9 is
there to catch that. The whole answer is embedded as well and reported in D7.

### D4. Graded score

Correct = 1.0, don't-know = 0, wrong = cosine similarity, with negative values set to 0. The
score is the mean over the 30 pictures. It is computed under both settings of D2:

- `graded_tallberg`: synonyms and narrower words are correct, so they get 1.0.
- `graded_exact`: 1.0 only for the exact target, as in the thesis.

The difference matters: in the thesis data Swedish SBERT gives *dromedar* 0.42 against *kamel*,
while the error *utter* gets 0.89 against *bäver*. Both scores are descriptive here and are not
part of D1.

### D5. MoCA, education and sex

The official MoCA total includes 1 extra point for 12 years of education or less, up to the
maximum of 30. It has no correction for sex. We do not know yet which total the file holds, so
there is a flag:

- `--moca-education-point included` (default): use `MOCA` as it is.
- `--moca-education-point not-included`: add 1 point where `EDU` is 12 or less, up to 30.

The default follows the official instructions, but it is an assumption: Borland et al. (2017),
the Swedish norms, analysed totals without the point. The term `education_12_or_less` in D1
(`edu_le12` in the code) takes care of most of this. With it, the closeness estimate is the same
under both settings, except through people who are already at 30.

Sex, education and age are covariates because all three predicted MoCA in the Swedish norms. Age
also covers the case that the file turns out to be a mixed-age patient sample. `--covariates`
changes the set.

### D6. Models

| Label | Role | Input text |
|---|---|---|
| Swedish-SBERT | main model, used for everything | the word as it is |
| Saga-v1 | BNT closeness only | with the prompt its model page gives for semantic similarity |
| Saga-v2 | BNT closeness only | the word as it is |

Revisions are pinned in the config. No model is added, dropped or re-prompted after the freeze.

### D7. Robustness table

Each row repeats D1 with one change. The main test decides; the table is reported in full
whatever it shows.

| ID | Change |
|---|---|
| R1 | whole answer instead of answer word |
| R2 | outcome is MMSE |
| R3 | outcome is the mean of standardised MMSE and standardised MoCA |
| R4 | the other setting of the MoCA education point |
| R5 | covariates are sex and education only |
| R6 | the other ordinary score: our own `tallberg` count under `tallberg`, `bnt_score` under `exact` |
| R7 | only wrong answers with at most three content words |
| R8 | only people with at least one wrong answer |
| R9 | turned round: one row per wrong answer, picture-centred similarity ~ standardised MoCA + ordinary score + covariates, standard errors clustered by person |
| R10 | Saga-v1 |
| R11 | Saga-v2 |
| R12 | the other setting of `--bnt-scoring`: correct answers, closeness and ordinary score all change together (D2) |

### D8. Secondary analyses

- **SVF.** `MoCA ~ covariates + svf_score + measure`, once each for `mean_cluster_size`,
  `switch_count`, `pairwise_similarity_mean` and `mean_word_frequency`, with Holm correction
  over the four. Thesis settings: Swedish SBERT, threshold 0.45, no re-calibration. In the
  synthetic data the cluster measures added nothing beyond word count; this asks the same
  question of real data.
- **Prediction of MoCA and MMSE.** Ridge and SVR with the parameter grids in
  `scripts/svf_linz_regression.py`, 5-fold cross-validation repeated 10 times, scaling and
  tuning inside the folds, no correlation filter. Feature sets: A = covariates; B = A + ordinary
  score + `svf_score`; C = B + don't-knows, closeness and the four SVF measures. Report the MAE
  of each set next to the MAE of always predicting the training mean, and C minus B with a 95%
  CI from 1,000 bootstrap samples of people.
- **Groups**, only if `Kategori` is in the file: group means, Kruskal-Wallis, and HC against AD
  effect sizes for the main scores, as in the thesis.

### D9. Check, freeze, run once

1. F commits code, config and methodology note, and tags the commit (suggested: `h70-v1`) before
   D starts.
2. D runs `check`. It reports counts only and must not compute any relation between BNT or SVF
   and MMSE or MoCA.
3. D reads `review_answers.csv` (answers and how many people gave them, no IDs, no test scores)
   and adds missing synonyms or filler words to `configs/h70.yaml` on the platform.
4. D confirms the two settings that depend on how the file was made, `--bnt-scoring` (D2) and
   `--moca-education-point` (D5). F writes them in the methodology note, with the reason.
   Nothing else may change after the tag.
5. D runs `run`, once. A rerun because of a bug is logged with date and reason in the
   methodology note.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import kruskal
from statsmodels.stats.multitest import multipletests

from .loader import h70Data
from .scores import SCORINGS, SVF_MEASURES, centred

# The ordinary score that goes with each setting of D2, and the other one (R6).
ORDINARY = {"tallberg": "bnt_score", "exact": "correct_exact"}
OTHER_ORDINARY = {"tallberg": "correct_tallberg", "exact": "bnt_score"}
OUTCOME = {"included": "moca", "not-included": "moca_plus_point"}  # D5
POWER_FACTOR = 2.8  # smallest effect found with 80% power, in standard errors
COEFFICIENT_COLUMNS = ["estimate", "se", "ci_low", "ci_high", "p", "n", "delta_r2",
                       "smallest_detectable"]

AGREEMENT_PAIRS = [  # our count, the delivered one
    ("correct_tallberg", "bnt_score"),
    ("correct_exact", "bnt_score"),
    ("unique_words", "svf_score"),
    ("total_words", "svf_score"),
    ("switch_count", "svf_switches"),
]


@dataclass(frozen=True)
class Settings:
    """What one run uses. ``models`` holds labels, the main model first."""
    scoring: str
    education_point: str
    covariates: tuple[str, ...]
    models: tuple[str, ...]
    min_persons: int


# ── Regression ──

def fit_ols(df: pd.DataFrame, outcome: str, terms: list[str], groups: str | None = None):
    """Least squares on the rows that have every value.

    Standard errors are HC3, or clustered by the column ``groups``. A term
    without variation is dropped, so check ``result.params`` for it.
    """
    complete = df[[outcome, *terms]].dropna().astype(float)
    varying = [term for term in terms if complete[term].nunique() > 1]
    model = sm.OLS(complete[outcome], sm.add_constant(complete[varying]))
    if groups is None:
        return model.fit(cov_type="HC3", use_t=True)
    return model.fit(cov_type="cluster", use_t=True,
                     cov_kwds={"groups": df.loc[complete.index, groups].to_numpy()})


def standardise(values: pd.Series) -> pd.Series:
    """Mean 0 and SD 1. Values without variation become 0."""
    spread = values.std()
    return (values - values.mean()) / spread if spread > 1e-12 else values * 0.0


def coefficients(result, terms: list[str], tested: str, without) -> pd.DataFrame:
    """One row per term. A term that was dropped for lack of variation has no estimate.

    The tested term also gets the R² it adds over ``without``, the same model
    without it, and the smallest effect the test could detect with 80% power.
    """
    interval = result.conf_int()
    table = pd.DataFrame({
        "estimate": result.params, "se": result.bse,
        "ci_low": interval[0], "ci_high": interval[1], "p": result.pvalues,
    }).rename(index={"const": "intercept"}).reindex(["intercept", *terms])
    table["n"] = int(result.nobs)
    if pd.notna(table.loc[tested, "estimate"]):
        table.loc[tested, "delta_r2"] = result.rsquared - without.rsquared
        table.loc[tested, "smallest_detectable"] = POWER_FACTOR * table.loc[tested, "se"]
    return table.reindex(columns=COEFFICIENT_COLUMNS).rename_axis("term").reset_index()


def no_estimates(terms: list[str], n: int) -> pd.DataFrame:
    """The table of a model that was not run because too few people are complete."""
    return pd.DataFrame({"term": ["intercept", *terms], "n": n}).reindex(
        columns=["term", *COEFFICIENT_COLUMNS])


# ── Main test and robustness (D1, D7) ──

def closeness_model(df: pd.DataFrame, *, outcome: str = "moca", covariates, ordinary: str,
                    closeness: str, min_persons: int = 30) -> pd.DataFrame:
    """D1. One row per term: term, estimate, se, ci_low, ci_high, p, n.

    The row ``closeness`` also has delta_r2 and smallest_detectable. Closeness is
    standardised over the people in the model.
    """
    return tested_model(df, outcome, [*covariates, ordinary, "dont_knows"], "closeness", closeness,
                        min_persons)


def tested_model(df: pd.DataFrame, outcome: str, others: list[str], name: str, column: str,
                 min_persons: int) -> pd.DataFrame:
    """outcome ~ others + the standardised ``column``, which is called ``name`` in the result."""
    terms = [*others, name]
    complete = df.assign(**{name: df[column]})[[outcome, *terms]].dropna()
    if len(complete) < min_persons:
        return no_estimates(terms, len(complete))
    complete = complete.assign(**{name: standardise(complete[name])})
    return coefficients(fit_ols(complete, outcome, terms), terms, name,
                        without=fit_ols(complete, outcome, others))


def main_test(people: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    return closeness_model(people, **main_arguments(settings))


def main_arguments(settings: Settings) -> dict:
    return {
        "outcome": OUTCOME[settings.education_point],
        "covariates": settings.covariates,
        "ordinary": ORDINARY[settings.scoring],
        "closeness": f"closeness_word_{settings.scoring}_{settings.models[0]}",
        "min_persons": settings.min_persons,
    }


def turned_round(answers: pd.DataFrame, persons: pd.DataFrame, *, covariates, ordinary: str,
                 similarity: str, outcome: str = "moca", min_persons: int = 30) -> dict:
    """R9. One row per wrong answer: centred similarity ~ standardised MoCA + ordinary + covariates.

    Standard errors are clustered by person. The estimate is similarity per
    standard deviation of MoCA, with MoCA standardised over the people in the model.
    """
    terms = [*covariates, ordinary, "cognition"]
    complete = persons.assign(cognition=persons[outcome])[terms].dropna()
    rows = pd.DataFrame({"row": answers["row"], "similarity": centred(answers, similarity)}).dropna()
    rows = rows[rows["row"].isin(complete.index)]
    complete = complete.loc[complete.index.isin(rows["row"])]
    complete = complete.assign(cognition=standardise(complete["cognition"]))
    rows = rows.join(complete, on="row")
    if len(complete) < min_persons or not rows["similarity"].std() > 1e-12:
        return {"n": len(complete), "n_answers": len(rows)}
    table = coefficients(fit_ols(rows, "similarity", terms, groups="row"), terms, "cognition",
                         without=fit_ols(rows, "similarity", terms[:-1]))
    tested = table.set_index("term").loc["cognition"].to_dict()
    return {**tested, "n": len(complete), "n_answers": len(rows)}


def robustness_table(answers: pd.DataFrame, people: pd.DataFrame, settings: Settings,
                     all_models: list[str]) -> pd.DataFrame:
    """D7. One row per ID; each repeats the main test with one change."""
    main = main_arguments(settings)
    scoring, label = settings.scoring, settings.models[0]
    other_scoring = "exact" if scoring == "tallberg" else "tallberg"
    other_point = "not-included" if settings.education_point == "included" else "included"
    both = people[["mmse", main["outcome"]]].dropna()
    people = people.assign(mmse_and_moca=both.apply(standardise).mean(axis=1))

    changes = [  # ID, what is changed, the people, the changed arguments
        ("R1", "whole answer instead of answer word", people,
         {"closeness": f"closeness_whole_{scoring}_{label}"}),
        ("R2", "outcome is MMSE", people, {"outcome": "mmse"}),
        ("R3", "outcome is the mean of standardised MMSE and MoCA", people,
         {"outcome": "mmse_and_moca"}),
        ("R4", f"education point {other_point}", people, {"outcome": OUTCOME[other_point]}),
        ("R5", "covariates are sex and education only", people, {"covariates": ("female", "edu")}),
        ("R6", f"ordinary score is {OTHER_ORDINARY[scoring]}", people,
         {"ordinary": OTHER_ORDINARY[scoring]}),
        ("R7", "only wrong answers with at most three content words", people,
         {"closeness": f"closeness_short_{scoring}_{label}"}),
        ("R8", "only people with at least one wrong answer",
         people[people[f"wrong_{scoring}"] > 0], {}),
        ("R9", "turned round: similarity of each wrong answer, from MoCA", None, {}),
        *((f"R{10 + i}", f"model {other}", people, {"closeness": f"closeness_word_{scoring}_{other}"})
          for i, other in enumerate(all_models[1:])),
        ("R12", f"BNT scoring {other_scoring}", people,
         main_arguments(replace(settings, scoring=other_scoring))),
    ]
    rows = []
    for name, change, sample, changed in changes:
        arguments, note, unit = {**main, **changed}, "", "standard deviation of closeness"
        if name == "R9":
            result = turned_round(
                answers, people, covariates=settings.covariates, ordinary=main["ordinary"],
                similarity=f"similarity_word_{scoring}_{label}", outcome=main["outcome"],
                min_persons=settings.min_persons)
            outcome, unit = "centred similarity", "standard deviation of MoCA"
        else:
            outcome = arguments["outcome"]
            if arguments["closeness"] not in sample:
                result, note = {}, "model not run"
            else:
                table = closeness_model(sample, **arguments).set_index("term")
                result = table.loc["closeness"].to_dict()
                note = without_variation(table.reset_index())
        if not note and pd.isna(result.get("estimate")):
            few = result.get("n", 0) < settings.min_persons
            note = f"not run: fewer than {settings.min_persons} people" if few else "no variation"
        rows.append({"id": name, "change": change, "outcome": outcome, "estimate_per": unit,
                     **result, "note": note})
    columns = ["id", "change", "outcome", "estimate_per", *COEFFICIENT_COLUMNS, "n_answers", "note"]
    return pd.DataFrame(rows).reindex(columns=columns)


def without_variation(table: pd.DataFrame) -> str:
    """Names the terms that were dropped because everyone has the same value."""
    if table["estimate"].isna().all():
        return ""
    dropped = table.loc[table["estimate"].isna(), "term"]
    return f"dropped, no variation: {', '.join(dropped)}" if len(dropped) else ""


# ── SVF (D8) ──

def svf_table(people: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """MoCA ~ covariates + svf_score + measure, once per measure, with Holm correction."""
    rows = []
    for measure in SVF_MEASURES:
        table = tested_model(people, OUTCOME[settings.education_point],
                             [*settings.covariates, "svf_score"], "measure", measure,
                             settings.min_persons)
        result = table.set_index("term").loc["measure"].to_dict()
        note = without_variation(table)
        if not note and pd.isna(result["estimate"]):
            note = f"not run: fewer than {settings.min_persons} people"
        rows.append({"measure": measure, "estimate_per": "standard deviation of the measure",
                     **result, "note": note})
    table = pd.DataFrame(rows).astype({"p": float})
    run = table["p"].notna()
    table["p_holm"] = np.nan
    if run.any():
        table.loc[run, "p_holm"] = multipletests(table.loc[run, "p"], method="holm")[1]
    return table[["measure", "estimate_per", *COEFFICIENT_COLUMNS, "p_holm", "note"]]


# ── Descriptions of people and scores ──

BACKGROUND = ["mmse", "moca", "female", "edu", "edu_le12", "age"]


def analysed(people: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """The people in the main test: those with every value it needs."""
    main = main_arguments(settings)
    needed = [main["outcome"], *settings.covariates, main["ordinary"], "dont_knows",
              main["closeness"]]
    return people[people[needed].notna().all(axis=1)]


def sample_table(data: h70Data, people: pd.DataFrame, settings: Settings,
                 names: dict[str, str]) -> pd.DataFrame:
    """People read, left out and analysed, then each variable over the people analysed.

    A person is left out for the first reason that applies, so the numbers add
    up. ``names`` gives the column names in the file.
    """
    rows = [{"what": "people read", "n": len(people)}]
    for issue in data.issues[data.issues["column"] == names["bnt"]].itertuples():
        rows.append({"what": f"left out: {issue.column}, {issue.problem}", "n": issue.n})
    left = people[people.index.isin(list(data.bnt))]
    needed = ["moca", *(["edu"] if settings.education_point == "not-included" else []),
              *settings.covariates, ORDINARY[settings.scoring]]
    for column in needed:
        missing = left[column].isna()
        if missing.any():
            name = {"female": names["sex"], "edu_le12": names["edu"]}.get(
                column, names.get(column, column))
            rows.append({"what": f"left out: no usable {name}", "n": int(missing.sum())})
            left = left[~missing]
    rows.append({"what": "analysed in the main test", "n": len(left)})
    outcome = OUTCOME[settings.education_point]
    variables = [*BACKGROUND, *([outcome] if outcome not in BACKGROUND else []),
                 "bnt_score", "svf_score", "svf_switches"]
    for column in variables:
        values = left[column].dropna()
        rows.append({"what": column, "n": len(values), "mean": values.mean(), "sd": values.std(),
                     "median": values.median(), "q1": values.quantile(0.25),
                     "q3": values.quantile(0.75)})
    return pd.DataFrame(rows, columns=["what", "n", "mean", "sd", "median", "q1", "q3"])


def score_table(people: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Mean and SD of every score over the people analysed, and its Spearman correlation with
    MoCA (the total in use, D5) and MMSE."""
    people = analysed(people, settings)
    outcomes = {"moca": OUTCOME[settings.education_point], "mmse": "mmse"}
    not_scores = {"person_id", "diagnosis", "moca_plus_point", *BACKGROUND}
    rows = []
    for score in people.columns.drop(list(not_scores), errors="ignore"):
        row = {"score": score, "n": int(people[score].notna().sum()),
               "mean": people[score].mean(), "sd": people[score].std()}
        for name, outcome in outcomes.items():
            both = people[[score, outcome]].dropna()
            row[f"spearman_{name}"] = spearman(both[score], both[outcome])
            row[f"n_{name}"] = len(both)
        rows.append(row)
    return pd.DataFrame(rows)


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Missing when either side does not vary."""
    varies = len(a) > 1 and a.nunique() > 1 and b.nunique() > 1
    return a.corr(b, method="spearman") if varies else np.nan


def picture_table(answers: pd.DataFrame, labels: list[str], pictures: list[str]) -> pd.DataFrame:
    """One row per picture: how it was answered, and how close its wrong answers were."""
    by_picture = answers["picture"]

    def count(mask: pd.Series) -> pd.Series:
        return mask.groupby(by_picture).sum()

    columns = {"n": answers.groupby("picture").size()}
    columns |= {f"correct_{s}": count(answers[f"status_{s}"] == "correct") for s in SCORINGS}
    columns["dont_know"] = count(answers["status_tallberg"].isin(["dont_know", "no_answer"]))
    columns |= {f"wrong_{s}": count(answers[f"status_{s}"] == "wrong") for s in SCORINGS}
    columns |= {f"similarity_{s}_{label}":
                answers[f"similarity_word_{s}_{label}"].groupby(by_picture).mean()
                for label in labels for s in SCORINGS}
    return pd.DataFrame(columns).reindex(pictures).rename_axis("picture").reset_index()


def group_table(people: pd.DataFrame, settings: Settings, small: int) -> pd.DataFrame | None:
    """D8, only with a diagnosis column: the layout of the thesis, one row per score.

    Groups of fewer than ``small`` people are left out, because the name of a rare
    diagnosis can point to a person. d is Cohen's d with the pooled SD, HC minus AD.
    """
    if "diagnosis" not in people:
        return None
    sizes = people["diagnosis"].value_counts()
    order = ["HC", "MCI", "non-AD", "AD"]
    groups = sorted(sizes.index[sizes >= small],
                    key=lambda g: (order.index(g) if g in order else len(order), g))
    main = f"closeness_word_{settings.scoring}_{settings.models[0]}"
    rows = []
    for score in ["bnt_score", "correct_tallberg", "correct_exact", "dont_knows", "graded_tallberg",
                  "graded_exact", main, "svf_score", "unique_words", *SVF_MEASURES]:
        values = {g: people.loc[people["diagnosis"] == g, score].dropna().astype(float)
                  for g in groups}
        tested = [v for v in values.values() if len(v) >= small]
        row = {"score": score, "kw_H": np.nan, "kw_p": np.nan}
        if len(tested) > 1 and pd.concat(tested).nunique() > 1:
            row["kw_H"], row["kw_p"] = kruskal(*tested)
        for g, v in values.items():
            row |= {f"n_{g}": len(v), f"mean_{g}": v.mean(), f"sd_{g}": v.std()}
        hc, ad = (values.get(g, pd.Series(dtype=float)) for g in ("HC", "AD"))
        row["d_HC_vs_AD"] = cohens_d(hc, ad) if min(len(hc), len(ad)) >= small else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def cohens_d(a: pd.Series, b: pd.Series) -> float:
    pooled = ((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2)
    return (a.mean() - b.mean()) / pooled ** 0.5 if pooled > 0 else np.nan


# ── Agreement with the delivered counts ──

def agreement_table(people: pd.DataFrame) -> pd.DataFrame:
    """How well our counts match the delivered ones. Difference = ours minus delivered."""
    rows = []
    for ours, delivered in AGREEMENT_PAIRS:
        if ours not in people:
            continue
        both = people[[ours, delivered]].dropna().astype(float)
        difference = both[ours] - both[delivered]
        rows.append({
            "ours": ours,
            "delivered": delivered,
            "n": len(both),
            "mean_difference": difference.mean(),
            "share_equal": (difference == 0).mean(),
            "share_within_1": (difference.abs() <= 1).mean(),
            "spearman": spearman(both[ours], both[delivered]),
        })
    return pd.DataFrame(rows)
