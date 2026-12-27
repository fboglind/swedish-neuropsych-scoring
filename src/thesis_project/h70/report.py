"""report.py: what is written to the output folder (Phase 6).

``tables/`` may leave the platform: no answers, no IDs, and no number that rests
on 1 to 4 people. ``keep_on_platform/`` may not leave it.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from .analysis import Settings, agreement_table, fit_ols, without_variation
from .loader import h70Data
from .scores import SCORINGS, count_answers, count_words

ORDER_PICTURES = ("säng", "penna")  # nearly everyone names these
GOOD_AGREEMENT = 0.80               # share of people whose count is within 1 of the delivered one
TELEPHONE_MAXIMUM = 22              # highest possible total in the telephone MoCA
PACKAGES = ("torch", "transformers", "sentence-transformers", "numpy", "pandas", "scipy",
            "statsmodels", "scikit-learn", "wordfreq")


# ── Small helpers ──

def people(n: int, small: int) -> str:
    """A number of people, with 1 to 4 written as <5."""
    return f"<{small}" if 0 < n < small else str(n)


def number(value, digits: int = 1) -> str:
    return "" if pd.isna(value) else f"{value:.{digits}f}"


def percent(value) -> str:
    return "" if pd.isna(value) else f"{100 * value:.1f}%"


def markdown_table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


# ── Writing files ──

def for_sending(table: pd.DataFrame, small: int, counts=("n",),
                rests_on: dict[str, str] | None = None) -> pd.DataFrame:
    """A table as it may leave the platform.

    ``counts`` are the columns with a number of people: 1 to 4 becomes <5. Every
    other number is emptied if it rests on 1 to 4 people, which ``rests_on`` looks
    up (column: its count); the default is the first count. Rounded to 6
    decimals, so that reruns give identical files.
    """
    sent = table.copy()
    for column in table.select_dtypes("number"):
        whole = table[column].map(lambda n: "" if pd.isna(n) else str(int(n)))
        if column in counts:
            sent[column] = whole.mask(table[column].between(1, small - 1), f"<{small}")
            continue
        hidden = table[(rests_on or {}).get(column, counts[0])].between(1, small - 1)
        if column in ("n_answers", "n_features"):
            sent[column] = whole.mask(hidden, "")
        else:
            sent[column] = (table[column].round(6) + 0.0).mask(hidden)  # + 0.0: no -0.0
    return sent


def send_scores(table: pd.DataFrame, small: int) -> pd.DataFrame:
    return for_sending(table, small, counts=("n", "n_moca", "n_mmse"),
                       rests_on={"spearman_moca": "n_moca", "spearman_mmse": "n_mmse"})


def send_pictures(table: pd.DataFrame, small: int) -> pd.DataFrame:
    counts = [c for c in table if c.startswith(("n", "correct_", "dont_know", "wrong_"))]
    return for_sending(table, small, counts=counts, rests_on={
        c: f"wrong_{c.split('_')[1]}" for c in table if c.startswith("similarity_")})


def send_groups(table: pd.DataFrame, small: int) -> pd.DataFrame:
    """The tests rest on groups of at least ``small`` people already."""
    groups = [c.removeprefix("n_") for c in table if c.startswith("n_")]
    sent = for_sending(table.assign(_enough=small), small,
                       counts=["_enough", *(f"n_{g}" for g in groups)],
                       rests_on={f"{part}_{g}": f"n_{g}" for g in groups for part in ("mean", "sd")})
    return sent.drop(columns="_enough")


def write_csv(table: pd.DataFrame, path: Path, *, mock: bool, excel: bool = False) -> None:
    """``excel`` adds the byte order mark that Excel needs to read å, ä and ö."""
    if mock:
        table = table.assign(mock="MOCK")
    table.to_csv(path, index=False, encoding="utf-8-sig" if excel else "utf-8")


# ── check ──

def review_table(answers: pd.DataFrame, pictures: list[str]) -> pd.DataFrame:
    """Every different answer and how many people gave it. Wrong answers come first."""
    columns = {"picture": "picture", "word_tallberg": "answer_word", "whole_answer": "whole_answer",
               "status_tallberg": "status_tallberg", "status_exact": "status_exact",
               "reason": "reason"}
    table = answers[list(columns)].fillna("").rename(columns=columns)
    table = table.groupby(list(table.columns), as_index=False).size()
    table = table.rename(columns={"size": "people"})
    status = ["wrong", "correct", "dont_know", "no_answer"]
    table = table.assign(
        _picture=table["picture"].map(pictures.index),
        _status=table["status_tallberg"].map(status.index),
    ).sort_values(["_picture", "_status", "people", "whole_answer"],
                  ascending=[True, True, False, True])
    return table[["picture", "answer_word", "whole_answer", "people",
                  "status_tallberg", "status_exact", "reason"]]


def check_report(data: h70Data, answers: pd.DataFrame, cfg: dict, *, scoring: str,
                 education_point: str, mock: bool = False) -> tuple[str, list[tuple]]:
    """The text of check_report.md, and its checks as (status, name, detail).

    Counts only: nothing here relates BNT or SVF to MMSE or MoCA (D9).
    """
    small, minimum = cfg["analysis"]["small_cell"], cfg["analysis"]["min_persons"]
    checks: list[tuple[str, str, str]] = []

    sections = [
        _file_section(data, cfg, small, checks),
        _sample_section(data.persons, small),
        _bnt_section(data, answers, small, scoring, checks),
        _svf_section(data, small, checks),
        _moca_section(data.persons, small, minimum, education_point, checks),
    ]
    complete = data.persons[["moca", "female", "edu", "age"]].notna().all(axis=1)
    n = int(complete[complete.index.isin(list(data.bnt))].sum())
    checks.append(("PASS" if n >= minimum else "WARN", "Enough people",
                   f"{people(n, small)} have BNT, MoCA, sex, education and age"
                   + ("" if n >= minimum else f"; below {minimum}, no regression is run")))

    text = "\n\n".join([
        f"# H70 check report{' (MOCK)' if mock else ''}",
        f"Settings: `--bnt-scoring {scoring}`, `--moca-education-point {education_point}`. "
        f"Numbers of people from 1 to {small - 1} are shown as <{small}, and values that rest on "
        "so few people are left empty.",
        "## Checks",
        markdown_table(["Result", "Check", "Detail"], checks),
        *sections,
    ])
    return text + "\n", checks


def _file_section(data: h70Data, cfg: dict, small: int, checks: list) -> str:
    optional = [f"`{name}` {'found' if column in data.persons else 'not in the file'}"
                for column, name in cfg["optional_columns"].items()]
    unusable = data.issues[data.issues["problem"].isin(["not a number", "impossible value"])]
    checks.append(("PASS", "Columns", f"all {len(cfg['columns'])} required columns found"))
    checks.append(
        ("WARN", "Values", f"unusable values in {', '.join(unusable['column'].unique())}: section 1")
        if len(unusable) else ("PASS", "Values", "every value is usable or plainly missing"))
    lines = [
        "## 1. File",
        f"Rows read: {people(len(data.persons), small)}. "
        f"All {len(cfg['columns'])} required columns found; {', '.join(optional)}.",
    ]
    if len(data.issues):
        lines.append(markdown_table(
            ["Column", "Problem", "People"],
            [[r.column, r.problem, people(r.n, small)] for r in data.issues.itertuples()]))
    else:
        lines.append("No missing or unusable values.")
    return "\n\n".join(lines)


def _sample_section(persons: pd.DataFrame, small: int) -> str:
    rows = [[label, *_spread(persons[column], small)]
            for label, column in [("MMSE", "mmse"), ("MoCA", "moca"), ("EDU", "edu"), ("AGE", "age")]]
    women = persons["female"].dropna()
    share = percent(women.mean()) if len(women) >= small else ""
    return "\n\n".join([
        "## 2. Sample",
        markdown_table(["", "People", "Median", "5th percentile", "95th percentile"], rows),
        f"Share of women: {share or 'not shown'} (of {people(len(women), small)}).",
    ])


def _bnt_section(data: h70Data, answers: pd.DataFrame, small: int, scoring: str,
                 checks: list) -> str:
    n = len(data.bnt)
    show = percent if n >= small else lambda value: ""
    left_out = len(data.persons) - n
    checks.append(("WARN" if left_out else "PASS", "BNT answers",
                   f"{people(left_out, small)} people left out of the BNT analyses"))

    correct = answers["status_tallberg"].eq("correct").groupby(answers["picture"]).mean()
    shares = [correct.get(picture, 0.0) for picture in ORDER_PICTURES]
    detail = ", ".join(f"{p} {show(s) or 'not shown'}" for p, s in zip(ORDER_PICTURES, shares))
    checks.append(
        ("PASS", "Picture order", f"correct on the first pictures: {detail}")
        if min(shares) >= 0.5 else
        ("STOP", "Picture order", "nobody has usable BNT answers")
        if n == 0 else
        ("STOP", "Picture order", f"fewer than half are correct ({detail}), so the order of the "
                                  "pictures is probably not the one in the config"))

    misplaced = misplaced_pictures(answers, small)
    checks.append(
        ("WARN", "Every picture", "these get another picture's name more often than their own: "
         + ", ".join(f"{picture} ({other})" for picture, other in misplaced.items()))
        if misplaced else
        ("PASS", "Every picture", "no picture gets another picture's name more often than its own"))

    agreement = _agreement(data.persons, count_answers(answers), "bnt_score")
    checks.append(_bnt_score_check(agreement, scoring, small))
    status = {s: answers[f"status_{s}"].value_counts(normalize=True) for s in SCORINGS}
    rows = [[label, *(show(status[s].get(key, 0.0)) for s in SCORINGS)]
            for label, key in [("correct", "correct"), ("wrong", "wrong"),
                               ("don't-know", "dont_know"), ("`NA`", "no_answer")]]
    long = show((answers["content_words"] > 3).mean())
    return "\n\n".join([
        "## 3. BNT",
        f"People: {people(n, small)}. Share of their answers under each setting:",
        markdown_table(["", *(f"`{s}`" for s in SCORINGS)], rows),
        f"Answers with more than three content words: {long or 'not shown'}.",
        "Both computed counts against `bnt_score` (difference = computed minus delivered). "
        "The choice of `--bnt-scoring` rests on this and on how `bnt_score` was made (D2):",
        _agreement_markdown(agreement, small),
    ])


def misplaced_pictures(answers: pd.DataFrame, small: int) -> dict[str, str]:
    """Pictures that at least ``small`` people call by another picture's name, and more people
    than use their own: the order in the file is then probably not the one in the config."""
    words = answers.assign(word=answers["whole_answer"].str.split()).explode("word")
    words = words[words["word"].isin(set(answers["picture"]))]
    used = words.drop_duplicates(["row", "picture", "word"]).groupby(["picture", "word"]).size()
    misplaced = {}
    for picture in answers["picture"].unique():
        names = used.loc[picture] if picture in used.index.get_level_values(0) else used.iloc[:0]
        if len(names) and names.max() >= small and names.max() > names.get(picture, 0):
            misplaced[picture] = names.idxmax()
    return misplaced


def _bnt_score_check(agreement: pd.DataFrame, scoring: str, small: int) -> tuple[str, str, str]:
    name = "`bnt_score`"
    fit = {s: agreement.loc[f"correct_{s}"] for s in SCORINGS}
    if fit[scoring]["n"] < small:
        return "WARN", name, "too few people to compare"
    other = next(s for s in SCORINGS if s != scoring)
    closeness = {s: (row["share_within_1"], row["share_equal"]) for s, row in fit.items()}
    if closeness[other] > closeness[scoring]:
        return "WARN", name, f"closer to the `{other}` count than to `{scoring}`, the setting in use"
    within = closeness[scoring][0]
    if within < GOOD_AGREEMENT:
        return "WARN", name, f"within 1 of the `{scoring}` count for only {percent(within)}"
    return "PASS", name, f"within 1 of the `{scoring}` count for {percent(within)}"


def _svf_section(data: h70Data, small: int, checks: list) -> str:
    words = count_words(data.svf)
    empty = int((words["total_words"] == 0).sum())
    checks.append(("WARN" if empty else "PASS", "SVF lists",
                   f"{people(empty, small)} people without any word"))

    agreement = _agreement(data.persons, words, "svf_score")
    best = agreement["share_within_1"].astype(float).fillna(0).idxmax()
    within = agreement.loc[best, "share_within_1"]
    if agreement.loc[best, "n"] < small:
        checks.append(("WARN", "`svf_score`", "too few people to compare"))
    else:
        checks.append(("PASS" if within >= GOOD_AGREEMENT else "WARN", "`svf_score`",
                       f"fits `{best}` best: within 1 for {percent(within)}"))
    rows = [[f"`{c}`", *_spread(words[c], small)] for c in ("total_words", "unique_words")]
    return "\n\n".join([
        "## 4. SVF",
        markdown_table(["Words per person", "People", "Median", "5th percentile",
                        "95th percentile"], rows),
        f"Empty lists: {people(empty, small)}. Computed counts against `svf_score`:",
        _agreement_markdown(agreement, small),
    ])


def _moca_section(persons: pd.DataFrame, small: int, minimum: int, education_point: str,
                  checks: list) -> str:
    # Was MoCA converted from MMSE? Then every MMSE value goes with one MoCA value.
    values = persons.dropna(subset=["mmse", "moca"]).groupby("mmse")["moca"].agg(["size", "nunique"])
    common = values[values["size"] >= small]
    converted = len(common) > 0 and (common["nunique"] == 1).all()
    if common.empty:
        checks.append(("WARN", "MoCA against MMSE", "too few people to tell"))
    else:
        checks.append(
            ("WARN", "MoCA against MMSE", "one MoCA value per MMSE value: MoCA was converted from MMSE")
            if converted else
            ("PASS", "MoCA against MMSE", "MoCA varies within MMSE values, so it was not converted"))

    highest, n = persons["moca"].max(), int(persons["moca"].notna().sum())
    if n < small:
        checks.append(("WARN", "MoCA version", "too few people to tell"))
    else:
        checks.append(
            ("PASS", "MoCA version", f"highest value {highest:g}")
            if highest > TELEPHONE_MAXIMUM else
            ("WARN", "MoCA version", f"highest value {highest:g}: {TELEPHONE_MAXIMUM} is the "
                                     "maximum of the telephone version"))

    hint = _education_hint(persons, minimum, education_point, checks)
    return "\n\n".join([
        "## 5. MoCA",
        f"MMSE values that at least {small} people have, and how many different MoCA values "
        "go with each:",
        markdown_table(["MMSE", "People", "Different MoCA values"],
                       [[f"{mmse:g}", r["size"], r["nunique"]] for mmse, r in common.iterrows()]),
        f"Highest MoCA value: {f'{highest:g}' if n >= small else 'not shown'}.",
        hint,
    ])


def _education_hint(persons: pd.DataFrame, minimum: int, education_point: str,
                    checks: list) -> str:
    """The edu_le12 estimate: near 1 if the MoCA total already includes the education point."""
    name, terms = "Education point", ["female", "edu", "edu_le12", "age"]
    complete = persons[["moca", *terms]].dropna()
    if len(complete) < minimum or complete["edu_le12"].nunique() < 2:
        checks.append(("WARN", name, "no estimate: too few people, or all on one side of 12 years"))
        return "Education point: no estimate."
    result = fit_ols(persons, "moca", terms)
    low, high = result.conf_int().loc["edu_le12"]
    estimate = f"{number(result.params['edu_le12'], 2)} (95% CI {low:.2f} to {high:.2f})"
    expected = 1 if education_point == "included" else 0
    if low <= 0 and high >= 1:
        status, verdict = "PASS", "fits both settings, so it does not settle the question"
    elif low <= expected <= high:
        status, verdict = "PASS", f"fits `{education_point}`"
    else:
        status, verdict = "WARN", f"does not fit `{education_point}`"
    checks.append((status, name, f"estimate {estimate}: {verdict}"))
    return (f"Education point: the `edu_le12` estimate in `moca ~ {' + '.join(terms)}` is "
            f"{estimate}, n = {int(result.nobs)}. Near 1 suggests that the point is already "
            "included, near 0 that it is not. This is only a hint; how the file was made decides.")


def _spread(values: pd.Series, small: int) -> list[str]:
    """People, median, 5th and 95th percentile."""
    values = values.dropna()
    if len(values) < small:
        return [people(len(values), small), "", "", ""]
    return [people(len(values), small), *(number(values.quantile(q)) for q in (0.5, 0.05, 0.95))]


def _agreement(persons: pd.DataFrame, counts: pd.DataFrame, delivered: str) -> pd.DataFrame:
    return agreement_table(counts.join(persons[[delivered]])).set_index("computed")


def _agreement_markdown(agreement: pd.DataFrame, small: int) -> str:
    rows = []
    for computed, row in agreement.iterrows():
        cells = [number(row["mean_difference"], 2), percent(row["share_equal"]),
                 percent(row["share_within_1"]), number(row["spearman"], 2)]
        rows.append([f"`{computed}`", people(row["n"], small),
                     *(cells if row["n"] >= small else [""] * len(cells))])
    return markdown_table(["Our count", "People", "Mean difference", "Equal", "Within 1",
                           "Spearman"], rows)


# ── run ──

def summary(main: pd.DataFrame, robustness: pd.DataFrame, data: h70Data, settings: Settings,
            *, mock: bool, small: int) -> str:
    """summary.md: the settings, the main result in a few lines, then tables 03 and 04."""
    left_out = len(data.persons) - len(data.bnt)
    groups = []
    if "diagnosis" in data.persons:
        sizes = data.persons["diagnosis"].value_counts()
        groups = [f"- People in diagnosis groups of fewer than {small}, left out of table 09: "
                  f"{people(int(sizes[sizes < small].sum()), small)}"]
    return "\n\n".join([
        f"# H70 results{' (MOCK: random embeddings, the numbers mean nothing)' if mock else ''}",
        "\n".join([
            f"- BNT scoring: `{settings.scoring}`",
            f"- MoCA education point: `{settings.education_point}`",
            f"- Covariates: {', '.join(settings.covariates)}",
            f"- Models: {', '.join(settings.models)} (the first is the main model)",
            f"- People read: {people(len(data.persons), small)}; left out of the BNT analyses: "
            f"{people(left_out, small)}",
            *groups,
        ]),
        "## Main result",
        main_result(main, settings.min_persons, small),
        f"Numbers of people from 1 to {small - 1} are shown as <{small}.",
        "## Table 03. Main test (D1)",
        _numbers_markdown(for_sending(main, small)),
        "## Table 04. Robustness (D7)",
        "The main test decides. Each row repeats it with one change.",
        _numbers_markdown(for_sending(robustness, small)),
    ]) + "\n"


def main_result(main: pd.DataFrame, minimum: int, small: int) -> str:
    row = main.set_index("term").loc["closeness"]
    n = int(row["n"])
    if n < minimum:
        return (f"No regression was run: {people(n, small)} people have every value, and at least "
                f"{minimum} are needed.")
    dropped = without_variation(main)
    if pd.isna(row["estimate"]):
        return f"No test: closeness is the same for everyone ({dropped})."
    p = "p < 0.0001" if row["p"] < 0.0001 else f"p = {row['p']:.4f}"
    return (
        f"Closeness: {row['estimate']:.2f} MoCA points per standard deviation "
        f"(95% CI {row['ci_low']:.2f} to {row['ci_high']:.2f}), {p}, "
        f"added R² = {row['delta_r2']:.4f}, N = {n}. "
        f"{'Significant' if row['p'] < 0.05 else 'Not significant'} at alpha = 0.05. "
        f"With 80% power the test could detect {row['smallest_detectable']:.2f} points."
        + (f" Covariates {dropped}." if dropped else "")
    )


def _numbers_markdown(table: pd.DataFrame) -> str:
    cells = [[number(cell, 4) if isinstance(cell, float) else cell for cell in row]
             for row in table.itertuples(index=False)]
    return markdown_table(list(table.columns), cells)


def write_manifest(path: Path, cfg: dict, config_path: Path, settings: Settings, *, encoding: str,
                   mock: bool) -> None:
    """What made the tables. Paths are left out, since they can name people."""
    accepted = [word for words in cfg["bnt"]["accepted"].values() for word in words]
    path.write_text(json.dumps({
        "date": date.today().isoformat(),
        "mock": "MOCK" if mock else False,
        "flags": {
            "bnt-scoring": settings.scoring,
            "moca-education-point": settings.education_point,
            "covariates": list(settings.covariates),
            "models": list(settings.models),
            "encoding": encoding,
        },
        "config": {
            "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "accepted_words": len(accepted),
            "filler_words": len(set(cfg["cleaning"]["stop_words"].split())),
        },
        "models": [{key: model.get(key) for key in ("label", "name", "revision", "prefix")}
                   for model in cfg["models"] if model["label"] in settings.models],
        "commit": _commit(),
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in PACKAGES},
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _commit() -> str | None:
    """The commit of this repository, if git and the repository are there."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
