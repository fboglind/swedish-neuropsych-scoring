"""Tests for the H70 loader (Phase 6, section 2). Every person here is invented."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from thesis_project.h70.loader import H70FileError, read_h70file

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "h70.yaml").read_text(encoding="utf-8"))
PICTURES = CFG["bnt"]["pictures"]


def person(number: int, **changes) -> dict:
    row = {
        "LOPNR": f"70{number:03d}", "MMSE": "28.0", "MOCA": "25", "SEX": "1", "EDU": "13",
        "AGE": "75.5", "svf_score": "2", "bnt_score": "30", "svf_switches": "1",
        "PROBNR": "hemligt-id", "BNT": ", ".join(PICTURES), "SVF": "gris, ko",
    }
    return {**row, **changes}


def write(folder: Path, people: list[dict], encoding: str = "utf-8") -> Path:
    path = folder / "invented.csv"
    with open(path, "w", encoding=encoding, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(people[0]), quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(people)
    return path


def problems(data) -> dict:
    return {(r.column, r.problem): r.n for r in data.issues.itertuples()}


def test_a_clean_file(tmp_path):
    data = read_h70file(write(tmp_path, [person(1), person(2, SEX="2", EDU="12")]), CFG)
    assert list(data.persons.columns) == [
        "person_id", "mmse", "moca", "female", "edu", "edu_le12", "age",
        "svf_score", "bnt_score", "svf_switches",
    ]
    assert data.persons.index.tolist() == [2, 3]  # row 1 is the header
    assert data.persons["person_id"].tolist() == ["70001", "70002"]
    assert data.persons["mmse"].tolist() == [28, 28]
    assert data.persons["female"].tolist() == [0, 1]
    assert data.persons["edu_le12"].tolist() == [0, 1]
    assert data.bnt == {2: PICTURES, 3: PICTURES}
    assert data.issues.empty


def test_literal_na_stays_text(tmp_path):
    answers = ["NA", *PICTURES[1:]]
    data = read_h70file(write(tmp_path, [person(1, BNT=", ".join(answers))]), CFG)
    assert data.bnt[2][0] == "NA"


def test_decimal_comma(tmp_path):
    data = read_h70file(write(tmp_path, [person(1, AGE="76,5", MMSE="25,0")]), CFG)
    assert data.persons.loc[2, "age"] == 76.5
    assert data.persons.loc[2, "mmse"] == 25


def test_unusable_values_become_missing_and_are_counted(tmp_path):
    people = [
        person(1, MMSE="31", MOCA="-1", SEX="3", EDU=""),
        person(2, MMSE="NA", MOCA="30.5", SEX="kvinna", EDU="NA"),
        person(3, MMSE="0", MOCA="30", SEX="2.0", EDU="12", AGE="inf"),
    ]
    data = read_h70file(write(tmp_path, people), CFG)
    columns = ["mmse", "moca", "female", "edu", "edu_le12"]
    assert data.persons.loc[[2, 3], columns].isna().all(axis=None)
    assert data.persons.loc[4, columns].tolist() == [0, 30, 1, 12, 1]
    assert problems(data) == {
        ("MMSE", "empty or NA"): 1, ("MMSE", "impossible value"): 1,
        ("MOCA", "impossible value"): 2,
        ("SEX", "not a number"): 1, ("SEX", "impossible value"): 1,
        ("EDU", "empty or NA"): 2,
        ("AGE", "not a number"): 1,
    }


def test_missing_codes_in_edu_and_age(tmp_path):
    people = [person(1, EDU="99", AGE="999"), person(2, EDU="-9", AGE="-1"),
              person(3, EDU="30", AGE="120")]
    data = read_h70file(write(tmp_path, people), CFG)
    assert data.persons.loc[[2, 3], ["edu", "edu_le12", "age"]].isna().all(axis=None)
    assert data.persons.loc[4, ["edu", "age"]].tolist() == [30, 120]
    assert problems(data) == {("EDU", "impossible value"): 2, ("AGE", "impossible value"): 2}


def test_29_answers_are_left_out_of_bnt_only(tmp_path):
    people = [person(i) for i in range(1, 21)]
    people[4]["BNT"] = ", ".join(PICTURES[:29])  # 1 of 20 is exactly 5%
    data = read_h70file(write(tmp_path, people), CFG)
    assert 6 not in data.bnt and len(data.bnt) == 19
    assert 6 in data.persons.index and 6 in data.svf
    assert problems(data) == {("BNT", "not 30 answers"): 1}


def test_too_many_rows_without_30_answers_stop(tmp_path):
    people = [person(i) for i in range(1, 21)]
    people[4]["BNT"] = people[9]["BNT"] = "hemlighet"
    with pytest.raises(H70FileError, match="2 of 20 rows .* rows 6, 11") as error:
        read_h70file(write(tmp_path, people), CFG)
    assert "hemlighet" not in str(error.value)


def test_only_na_is_left_out_but_does_not_stop(tmp_path):
    people = [person(1, BNT=", ".join(["NA"] * 30)), person(2)]
    data = read_h70file(write(tmp_path, people), CFG)
    assert list(data.bnt) == [3]
    assert problems(data) == {("BNT", "all 30 answers are NA"): 1}


def test_svf_words(tmp_path):
    people = [person(1, SVF="Gris, ko , , NA,gris"), person(2, SVF="NA")]
    data = read_h70file(write(tmp_path, people), CFG)
    assert data.svf == {2: ["gris", "ko", "gris"], 3: []}
    assert problems(data) == {("SVF", "no words"): 1}


def test_duplicate_id_stops_without_showing_it(tmp_path):
    people = [person(1), person(2), person(3, LOPNR=" 70001")]
    with pytest.raises(H70FileError, match="LOPNR is not unique: rows 2, 4") as error:
        read_h70file(write(tmp_path, people), CFG)
    assert "70001" not in str(error.value)


def test_missing_columns_are_listed(tmp_path):
    row = person(1)
    del row["MOCA"], row["SVF"]
    with pytest.raises(H70FileError, match="missing columns: MOCA, SVF"):
        read_h70file(write(tmp_path, [row]), CFG)


def test_column_names_ignore_case_and_spaces(tmp_path):
    row = {f" {name.swapcase()} ": value for name, value in person(1).items()}
    data = read_h70file(write(tmp_path, [row]), CFG)
    assert data.persons.loc[2, "moca"] == 25


def test_kategori_is_read_when_present(tmp_path):
    people = [person(1, Kategori="HC"), person(2, Kategori="")]
    data = read_h70file(write(tmp_path, people), CFG)
    assert data.persons.loc[2, "diagnosis"] == "HC"
    assert pd.isna(data.persons.loc[3, "diagnosis"])


def test_probnr_never_appears(tmp_path):
    data = read_h70file(write(tmp_path, [person(1), person(2)]), CFG)
    everything = data.persons.to_csv() + data.issues.to_csv() + repr(data.bnt) + repr(data.svf)
    assert "hemligt-id" not in everything and "probnr" not in everything.lower()


def test_config_cannot_ask_for_probnr(tmp_path):
    cfg = {**CFG, "columns": {**CFG["columns"], "person_id": "PROBNR"}}
    with pytest.raises(H70FileError, match="PROBNR"):
        read_h70file(write(tmp_path, [person(1)]), cfg)


def test_wrong_encoding_suggests_latin_1(tmp_path):
    path = write(tmp_path, [person(1)], encoding="latin-1")
    with pytest.raises(H70FileError, match="--encoding latin-1"):
        read_h70file(path, CFG)
    assert read_h70file(path, CFG, encoding="latin-1").bnt[2][0] == "säng"


def test_unquoted_list_stops(tmp_path):
    """pandas alone would keep the first animal and drop the rest in silence."""
    path = write(tmp_path, [person(1), person(2)])
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"gris, ko"', "gris, ko", 1), encoding="utf-8")
    with pytest.raises(H70FileError, match="12 fields, but not row 2$"):
        read_h70file(path, CFG)


def test_empty_files_stop(tmp_path):
    path = write(tmp_path, [person(1)])
    path.write_text(path.read_text(encoding="utf-8").splitlines()[0], encoding="utf-8")
    with pytest.raises(H70FileError, match="no rows"):
        read_h70file(path, CFG)
    path.write_text("", encoding="utf-8")
    with pytest.raises(H70FileError, match="empty"):
        read_h70file(path, CFG)


def test_fake_file_has_the_layout_and_loads(tmp_path):
    """The fake file is the same for every PYTHONHASHSEED and has nothing to complain about."""
    texts = []
    for hash_seed in ("1", "2"):
        path = tmp_path / f"fake{hash_seed}.csv"
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_fake_h70file.py"),
             "--n", "40", "--seed", "42", "--out", str(path)],
            check=True, capture_output=True, env={**os.environ, "PYTHONHASHSEED": hash_seed},
        )
        texts.append(path.read_text(encoding="utf-8"))
    assert texts[0] == texts[1]
    lines = texts[0].splitlines()
    assert lines[0] == ('LOPNR,"MMSE","MOCA","SEX","EDU","AGE","svf_score","bnt_score",'
                        '"svf_switches","PROBNR","BNT","SVF"')
    assert lines[1].startswith('90001,"') and lines[40].startswith('90040,"')
    assert all('"00-0000-00"' in line for line in lines[1:])
    data = read_h70file(path, CFG)
    assert len(data.persons) == len(data.bnt) == len(data.svf) == 40
    assert data.issues.empty
