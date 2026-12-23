"""Tests for the H70 command line, on fake and invented people (Phase 6, sections 6 to 8)."""
import copy
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from test_h70loader import CFG, PICTURES, person, write

from thesis_project.h70 import cli, prediction
from thesis_project.h70.analysis import agreement_table
from thesis_project.h70.answers import tokenise
from thesis_project.h70.loader import read_h70file
from thesis_project.h70.report import for_sending
from thesis_project.h70.scores import classify_answers

ROOT = Path(__file__).resolve().parents[1]
N_FAKE = 80


@pytest.fixture(scope="module")
def fake(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("fake") / "fake.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_fake_h70file.py"),
                    "--n", str(N_FAKE), "--seed", "42", "--out", str(path)],
                   check=True, capture_output=True)
    return path


@pytest.fixture(autouse=True)
def quick_prediction(monkeypatch):
    """One repeat and one value per parameter. The real ones are tested in test_h70analysis.py."""
    monkeypatch.setattr(prediction, "REPEATS", 1)
    monkeypatch.setattr(prediction, "METHODS", {
        name: (estimator, {key: values[:1] for key, values in grid.items()})
        for name, (estimator, grid) in prediction.METHODS.items()})


def with_kategori(fake: Path, folder: Path) -> Path:
    """The fake file with diagnoses, one of them so rare that its name could point to a person."""
    with open(fake, encoding="utf-8", newline="") as file:
        header, *rows = csv.reader(file)
    groups = ["HC", "MCI", "non-AD", "AD"]
    labels = ["Raritet" if i < 3 else "" if i < 6 else groups[i % 4] for i in range(len(rows))]
    path = folder / "kategori.csv"
    with open(path, "w", encoding="utf-8", newline="") as file:
        csv.writer(file, quoting=csv.QUOTE_ALL).writerows(
            [[*header, "Kategori"], *([*row, label] for row, label in zip(rows, labels))])
    return path


def run_check(path: Path, out: Path, *flags: str) -> tuple[int, dict, str]:
    """Exit code, {check: status} and the report."""
    code = cli.main(["check", "--input", str(path), "--out", str(out), *flags])
    text = (out / "tables" / "check_report.md").read_text(encoding="utf-8")
    found = re.findall(r"^\| (PASS|WARN|STOP) \| `?([^|`]+?)`? \|", text, re.M)
    return code, {name: status for status, name in found}, text


def test_check_on_the_fake_file(fake, tmp_path):
    code, checks, text = run_check(fake, tmp_path)
    assert code == 0
    assert set(checks.values()) == {"PASS"}
    assert "MOCK" not in text
    assert "(MOCK)" in run_check(fake, tmp_path, "--mock")[2]


def test_nothing_personal_in_what_is_sent(fake, tmp_path, capsys):
    """No ID and no wrong answer in tables/ or on the screen, after check and run.

    Words that are there without any wrong answer are the report's own (English
    "is" is also Swedish for ice).
    """
    def words_sent(path: Path, out: Path) -> tuple[str, set]:
        for command in ("check", "run"):
            assert cli.main([command, "--input", str(path), "--out", str(out), "--mock"]) == 0
        files = sorted((out / "tables").iterdir())
        assert {"check_report.md", "summary.md", "manifest.json"} < {f.name for f in files}
        text = "\n".join([*(f.read_text(encoding="utf-8") for f in files), capsys.readouterr().out])
        return text, set(tokenise(text))

    _, own_words = words_sent(write(tmp_path, [person(i) for i in range(1, 41)]), tmp_path / "a")
    text, words = words_sent(with_kategori(fake, tmp_path), tmp_path / "b")
    assert (tmp_path / "b" / "tables" / "09_groups.csv").is_file()
    assert "raritet" not in words
    data = read_h70file(fake, CFG)
    answers = classify_answers(data.bnt, CFG)
    wrong = answers.loc[answers["status_exact"] == "wrong", "answer"]
    secret = {word for answer in wrong for word in tokenise(answer)} - set(PICTURES) - own_words
    assert len(secret) > 100
    assert not secret & words
    # Whole numbers only: an estimate such as 0.190123 may contain the digits of an ID.
    numbers = {number.strip(".") for number in re.findall(r"[\d.]+", text)}
    assert not numbers & set(data.persons["person_id"])


def test_review_file(fake, tmp_path):
    run_check(fake, tmp_path)
    review = pd.read_csv(tmp_path / "keep_on_platform" / "review_answers.csv", encoding="utf-8-sig")
    assert list(review.columns) == ["picture", "answer_word", "whole_answer", "people",
                                    "status_tallberg", "status_exact", "reason"]
    assert review["people"].sum() == N_FAKE * 30
    assert review["picture"].drop_duplicates().tolist() == PICTURES
    assert not review.duplicated(["picture", "whole_answer", "status_tallberg"]).any()


def test_same_files_for_every_hash_seed(fake, tmp_path):
    script = [str(ROOT / "h70pipeline.py")]
    one_repeat = ["-c", "from thesis_project.h70 import cli, prediction; prediction.REPEATS = 1; "
                        "raise SystemExit(cli.main())"]
    outputs = []
    for hash_seed in ("1", "2"):
        out = tmp_path / hash_seed
        for start, command in ((script, "check"), (one_repeat, "run")):
            subprocess.run([sys.executable, *start, command, "--mock",
                            "--input", str(fake), "--out", str(out)],
                           check=True, capture_output=True, cwd=tmp_path,
                           env={**os.environ, "PYTHONHASHSEED": hash_seed})
        files = {p.name: p.read_text(encoding="utf-8") for p in (out / "tables").iterdir()}
        files["manifest.json"] = {**json.loads(files["manifest.json"]), "date": None}
        outputs.append(files)
    assert outputs[0] == outputs[1]


def test_wrong_picture_order_stops(tmp_path):
    people = [person(i, BNT=", ".join(reversed(PICTURES))) for i in range(1, 11)]
    code, checks, _ = run_check(write(tmp_path, people), tmp_path)
    assert code == 1 and checks["Picture order"] == "STOP"


def test_swapped_pictures_are_noticed(tmp_path):
    """The first two pictures are right, but såg and kam have changed places."""
    swapped = PICTURES.copy()
    kam, saw = swapped.index("kam"), swapped.index("såg")
    swapped[kam], swapped[saw] = swapped[saw], swapped[kam]
    people = [person(i, BNT=", ".join(swapped)) for i in range(1, 11)]
    code, checks, text = run_check(write(tmp_path, people), tmp_path)
    assert code == 0 and checks["Picture order"] == "PASS" and checks["Every picture"] == "WARN"
    assert "kam (såg), såg (kam)" in text


def test_small_numbers_are_hidden(tmp_path):
    """Four people: the command finishes, but shows no value that rests on them."""
    people = [person(i, MMSE=str(20 + i), EDU="") for i in range(1, 5)]
    code, checks, text = run_check(write(tmp_path, people), tmp_path)
    assert code == 0
    assert checks["Education point"] == checks["Enough people"] == "WARN"
    assert "Rows read: <5." in text
    assert "| EDU | empty or NA | <5 |" in text
    assert "| MMSE | <5 |  |  |  |" in text
    assert "| correct |  |  |" in text
    assert "%" not in text.split("## 1. File")[1].replace("95%", "")


def test_converted_moca_and_telephone_version_are_noticed(tmp_path):
    people = [person(i, MMSE=str(20 + i % 5), MOCA=str(17 + i % 5)) for i in range(1, 41)]
    _, checks, text = run_check(write(tmp_path, people), tmp_path)
    assert checks["MoCA against MMSE"] == checks["MoCA version"] == "WARN"
    assert "| 20 | 8 | 1 |" in text


@pytest.mark.parametrize("added, included, not_included", [(1, "PASS", "WARN"), (0, "WARN", "PASS")])
def test_education_point_hint(tmp_path, added, included, not_included):
    """MoCA is exactly 20 (or one more up to 12 years), apart from a small ripple."""
    people = [
        person(i, EDU=str(edu), AGE=str(70 + i % 7), SEX=str(1 + i % 2),
               MOCA=str(20 + added * (edu <= 12) + 0.1 * (i % 3)))
        for i in range(1, 201) for edu in [8 + i % 9]
    ]
    path = write(tmp_path, people)
    assert run_check(path, tmp_path)[1]["Education point"] == included
    flags = ("--moca-education-point", "not-included")
    assert run_check(path, tmp_path, *flags)[1]["Education point"] == not_included


def test_bnt_score_points_to_the_other_setting(tmp_path):
    """If bnt_score counts only exact words, check says so."""
    answers = ["säng", "blyertspenna", "domarpipa", *PICTURES[3:]]
    people = [person(i, BNT=", ".join(answers), bnt_score="28") for i in range(1, 11)]
    path = write(tmp_path, people)
    code, checks, text = run_check(path, tmp_path)
    assert checks["bnt_score"] == "WARN" and "closer to our `exact` count" in text
    assert run_check(path, tmp_path, "--bnt-scoring", "exact")[1]["bnt_score"] == "PASS"


def test_agreement_table():
    people = pd.DataFrame({"correct_tallberg": [10, 12, 15, 9], "bnt_score": [10, 13, 12, None]})
    row = agreement_table(people).iloc[0]
    assert (row["n"], row["mean_difference"]) == (3, pytest.approx(2 / 3))
    assert (row["share_equal"], row["share_within_1"]) == (pytest.approx(1 / 3), pytest.approx(2 / 3))
    assert row["spearman"] == pytest.approx(0.5)


def test_unusable_file_stops_with_a_plain_message(tmp_path, capsys):
    path = write(tmp_path, [person(1), person(1)])
    assert cli.main(["check", "--input", str(path), "--out", str(tmp_path / "out")]) == 1
    assert capsys.readouterr().err.strip() == "STOP: LOPNR is not unique: rows 2, 3"
    assert not (tmp_path / "out").exists()


def test_a_crash_never_quotes_an_answer(tmp_path, capsys, monkeypatch):
    def crash(*_):
        raise ValueError("could not use 'hemlighet'")

    monkeypatch.setattr(cli, "classify_answers", crash)
    assert cli.main(["check", "--input", str(write(tmp_path, [person(1)])),
                     "--out", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert "unexpected ValueError" in error and "in crash" in error
    assert "hemlighet" not in error


@pytest.mark.parametrize("change, message", [
    (lambda c: c["bnt"]["accepted"].update(kam=["Hårborste"]), "not a single word"),
    (lambda c: c["bnt"]["accepted"].update(kam=["liten borste"]), "not a single word"),
    (lambda c: c["bnt"]["accepted"].update(kam=[False]), "not a single word"),  # YAML: no
    (lambda c: c["bnt"]["accepted"].update(kam=None), "write \\[word, word\\]"),
    (lambda c: c["bnt"]["accepted"].update(kamm=["borste"]), "not a picture"),
    (lambda c: c["cleaning"].update(stop_words="jag bädd"), "both a picture word and a filler"),
])
def test_slips_in_an_edited_config_are_caught(tmp_path, change, message):
    cfg = copy.deepcopy(CFG)
    change(cfg)
    path = tmp_path / "edited.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    with pytest.raises(cli.H70FileError, match=message):
        cli.load_config(path)


# ── run ──

RUN_FILES = {
    "tables": {"01_sample.csv", "02_scores.csv", "03_main_test.csv", "04_robustness.csv",
               "05_pictures.csv", "06_svf.csv", "07_agreement.csv", "08_prediction.csv", "summary.md",
               "manifest.json"},
    "keep_on_platform": {"person_scores.csv", "answers_scored.csv"},
}


def run_mock(path: Path, out: Path, *flags: str) -> Path:
    assert cli.main(["run", "--mock", "--input", str(path), "--out", str(out), *flags]) == 0
    return out / "tables"


def test_run_writes_every_file_and_marks_it_mock(fake, tmp_path):
    run_mock(fake, tmp_path)
    for folder, names in RUN_FILES.items():
        assert {p.name for p in (tmp_path / folder).iterdir()} == names
        for name in names:
            assert "MOCK" in (tmp_path / folder / name).read_text(encoding="utf-8"), name
    people = pd.read_csv(tmp_path / "keep_on_platform" / "person_scores.csv")
    assert people["LOPNR"].tolist() == list(range(90001, 90001 + N_FAKE))
    assert (people["correct_exact"] <= people["correct_tallberg"]).all()
    total = people[["correct_tallberg", "wrong_tallberg", "dont_knows"]].sum(axis=1)
    assert (total == 30).all()


def test_r12_equals_a_run_with_the_other_setting(fake, tmp_path):
    robustness = pd.read_csv(run_mock(fake, tmp_path / "a") / "04_robustness.csv").set_index("id")
    other = pd.read_csv(run_mock(fake, tmp_path / "b", "--bnt-scoring", "exact")
                        / "03_main_test.csv").set_index("term")
    columns = ["estimate", "se", "ci_low", "ci_high", "p", "n", "delta_r2", "smallest_detectable"]
    assert robustness.loc["R12", columns].tolist() == other.loc["closeness", columns].tolist()


def test_four_people_run_through_without_regressions(tmp_path):
    tables = run_mock(write(tmp_path, [person(i) for i in range(1, 5)]), tmp_path)
    assert "No regression was run: <5 people" in (tables / "summary.md").read_text(encoding="utf-8")
    main = pd.read_csv(tables / "03_main_test.csv")
    assert main["estimate"].isna().all() and set(main["n"]) == {"<5"}
    robustness = pd.read_csv(tables / "04_robustness.csv")
    assert len(robustness) == 12 and robustness["estimate"].isna().all()
    predicted = pd.read_csv(tables / "08_prediction.csv")
    assert len(predicted) == 12 and predicted["mae"].isna().all()
    assert set(predicted["n"]) == {"<5"} and set(predicted["note"]) == {"not run: fewer than 30 people"}


def test_chosen_models_and_covariates(fake, tmp_path):
    tables = run_mock(fake, tmp_path, "--models", "Saga-v2", "--covariates", "female", "age")
    notes = pd.read_csv(tables / "04_robustness.csv").set_index("id")["note"]
    assert notes["R10"] == "model not run" and pd.isna(notes["R11"])
    assert json.loads((tables / "manifest.json").read_text())["flags"]["models"] == [
        "Swedish-SBERT", "Saga-v2"]
    assert pd.read_csv(tables / "03_main_test.csv")["term"].tolist() == [
        "intercept", "female", "age", "bnt_score", "dont_knows", "closeness"]


def test_prediction_table_as_sent(fake, tmp_path):
    table = pd.read_csv(run_mock(fake, tmp_path) / "08_prediction.csv", dtype=str)
    assert table["n_features"].tolist() == ["4", "6", "12"] * 4
    assert table["mae"].notna().all() and set(table["n"]) == {str(N_FAKE)}
    assert table["c_minus_b"].notna().tolist() == [False, False, True] * 4


def test_groups_only_with_kategori(fake, tmp_path):
    tables = run_mock(with_kategori(fake, tmp_path), tmp_path)
    groups = pd.read_csv(tables / "09_groups.csv").set_index("score")
    assert [c for c in groups if c.startswith("n_")] == ["n_HC", "n_MCI", "n_non-AD", "n_AD"]
    assert groups.loc["bnt_score", ["kw_H", "kw_p", "d_HC_vs_AD"]].notna().all()
    assert "left out of table 09: <5" in (tables / "summary.md").read_text(encoding="utf-8")


def test_no_small_count_in_any_table(tmp_path):
    """Forty people, where most pictures get 0 to 3 wrong answers and one gets 20."""
    people = []
    for i in range(1, 41):
        answers = PICTURES.copy()
        answers[2 + i % 20] = "djur"
        if i % 2:
            answers[25] = "NA" if i < 6 else "staket"
        people.append(person(i, BNT=", ".join(answers), MOCA=str(20 + i % 9), EDU=str(9 + i % 7),
                             AGE=str(70 + i % 11), SEX=str(1 + i % 2), bnt_score=str(26 + i % 5),
                             MMSE=str(22 + i) if i < 4 else "", Kategori="HC" if i < 30 else "AD"))
    tables = run_mock(write(tmp_path, people), tmp_path)
    for path in tables.glob("*.csv"):
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        for column in table.columns.drop("n_features", errors="ignore"):  # not a number of people
            if column == "n" or column.startswith(("n_", "correct_", "wrong_", "dont_know")):
                assert not set(table[column]) & {"1", "2", "3", "4"}, (path.name, column)
    pictures = pd.read_csv(tables / "05_pictures.csv").set_index("picture")
    assert pictures.loc["kam", "wrong_exact"] == "<5"
    assert pd.isna(pictures.loc["kam", "similarity_exact_Swedish-SBERT"])
    lock = pictures.loc["lås"]
    assert lock["dont_know"] == "<5" and int(lock["wrong_exact"]) >= 5
    assert pd.notna(lock["similarity_exact_Swedish-SBERT"])
    scores = pd.read_csv(tables / "02_scores.csv").set_index("score")
    assert set(scores["n_mmse"]) == {"<5"} and scores["spearman_mmse"].isna().all()
    sample = pd.read_csv(tables / "01_sample.csv").set_index("what")
    assert sample.loc["mmse", "n"] == "<5" and pd.isna(sample.loc["mmse", "mean"])


def test_unknown_model_stops(fake, tmp_path, capsys):
    assert cli.main(["run", "--mock", "--input", str(fake), "--out", str(tmp_path),
                     "--models", "KB-BERT"]) == 1
    assert "unknown model KB-BERT" in capsys.readouterr().err


def test_numbers_that_rest_on_few_people_are_emptied():
    table = pd.DataFrame({"what": ["a", "b", "c"], "n": [4, 5, 0], "n_answers": [9, 9, 0],
                          "mean": [1.23456789, 1.23456789, None], "zero": [0.0, -1e-9, None]})
    sent = for_sending(table, 5)
    assert sent["n"].tolist() == ["<5", "5", "0"]
    assert sent["n_answers"].tolist() == ["", "9", "0"]
    assert sent["mean"].isna().tolist() == [True, False, True] and sent.loc[1, "mean"] == 1.234568
    assert str(sent.loc[1, "zero"]) == "0.0"
