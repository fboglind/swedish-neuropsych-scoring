"""loader.py: read the H70 file (Phase 6, section 2).

Messages name columns and row numbers, never answers or IDs. Rows are numbered
as in a spreadsheet: the header is row 1 and the first person is row 2.
"""
from __future__ import annotations

import csv
import logging
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .answers import tokenise

logger = logging.getLogger(__name__)

MAX_BAD_BNT = 0.05  # share of rows without exactly 30 answers; above this, stop
# Values outside these limits are impossible. For edu and age they catch missing codes like 999.
LIMITS = {"mmse": (0, 30), "moca": (0, 30), "edu": (0, 30), "age": (0, 120)}


class H70FileError(ValueError):
    """The file cannot be used as it is. The message is safe to show: no answers, no IDs."""


@dataclass
class h70Data:
    persons: pd.DataFrame       # one row per person, index = row number in the file
    bnt: dict[int, list[str]]   # row number -> 30 raw answers
    svf: dict[int, list[str]]   # row number -> lowercased words in spoken order
    issues: pd.DataFrame        # column, problem, n


def read_h70file(path: Path, cfg: dict, encoding: str = "utf-8-sig") -> h70Data:
    raw = _read_columns(path, cfg, encoding)
    names = {**cfg["columns"], **cfg["optional_columns"]}  # internal name -> name in the file
    issues: list[tuple[str, str, int]] = []

    def note(column: str, problem: str, rows) -> None:
        if len(rows):
            issues.append((names[column], problem, len(rows)))
            logger.warning("%s: %s, %s", names[column], problem, _rows(rows))

    def numbers(column: str) -> pd.Series:
        """Text to numbers. What cannot be used becomes missing and is counted."""
        text = raw[column].str.strip()
        empty = text.str.upper().isin(["", "NA"])
        values = text.map(_number).astype(float)
        possible = values.isin([1, 2]) if column == "sex" else values.between(
            *LIMITS.get(column, (-math.inf, math.inf)))
        impossible = values.notna() & ~possible
        note(column, "empty or NA", raw.index[empty])
        note(column, "not a number", raw.index[~empty & values.isna()])
        note(column, "impossible value", raw.index[impossible])
        return values.mask(impossible)

    ids = raw["person_id"].str.strip()
    repeated = raw.index[ids.duplicated(keep=False)]
    if len(repeated):
        raise H70FileError(f"{names['person_id']} is not unique: {_rows(repeated)}")

    sex = numbers("sex")
    edu = numbers("edu")
    persons = pd.DataFrame({
        "person_id": ids,
        "mmse": numbers("mmse"),
        "moca": numbers("moca"),
        "female": sex.map({1: 0.0, 2: 1.0}),
        "edu": edu,
        "edu_le12": (edu <= 12).astype(float).where(edu.notna()),
        "age": numbers("age"),
        "svf_score": numbers("svf_score"),
        "bnt_score": numbers("bnt_score"),
        "svf_switches": numbers("svf_switches"),
    })
    if "diagnosis" in raw:
        diagnosis = raw["diagnosis"].str.strip()
        empty = diagnosis.str.upper().isin(["", "NA"])
        note("diagnosis", "empty or NA", raw.index[empty])
        persons["diagnosis"] = diagnosis.mask(empty)

    n_pictures = len(cfg["bnt"]["pictures"])
    bnt, wrong_length, silent = {}, [], []
    for row, text in raw["bnt"].items():
        answers = [a.strip() for a in text.split(",")]
        if len(answers) != n_pictures:
            wrong_length.append(row)
        elif all(tokenise(a) in ([], ["na"]) for a in answers):
            silent.append(row)
        else:
            bnt[row] = answers
    if len(wrong_length) > MAX_BAD_BNT * len(raw):
        raise H70FileError(
            f"{names['bnt']}: {len(wrong_length)} of {len(raw)} rows do not have exactly "
            f"{n_pictures} answers, more than {MAX_BAD_BNT:.0%}: {_rows(wrong_length)}"
        )
    note("bnt", f"not {n_pictures} answers", wrong_length)
    note("bnt", f"all {n_pictures} answers are NA", silent)

    svf = {}
    for row, text in raw["svf"].items():
        words = [w.strip().lower() for w in unicodedata.normalize("NFC", text).split(",")]
        svf[row] = [w for w in words if w not in ("", "na")]
    note("svf", "no words", [row for row, words in svf.items() if not words])

    return h70Data(persons, bnt, svf, pd.DataFrame(issues, columns=["column", "problem", "n"]))


def _read_columns(path: Path, cfg: dict, encoding: str) -> pd.DataFrame:
    """The columns named in the config, as text, under their internal names."""
    wanted = {**cfg["columns"], **cfg["optional_columns"]}
    forbidden = set(wanted.values()) & set(cfg["never_read"])
    if forbidden:
        raise H70FileError(f"the config both reads and forbids: {', '.join(sorted(forbidden))}")
    try:
        header = _check_shape(path, encoding)
        position = _find_columns(header, wanted, required=cfg["columns"])
        raw = pd.read_csv(path, usecols=list(position.values()), dtype=str,
                          keep_default_na=False, encoding=encoding)
    except UnicodeDecodeError:
        raise H70FileError(f"the file is not in {encoding}; try --encoding latin-1") from None
    if raw.empty:
        raise H70FileError("the file has no rows below the header")
    raw.columns = sorted(position, key=position.get)
    raw.index = range(2, len(raw) + 2)
    return raw


def _check_shape(path: Path, encoding: str) -> list[str]:
    """The header, once every row is known to have as many fields as it.

    pandas drops surplus fields without a word when only some columns are read,
    so an unquoted list of animals would silently become one animal.
    """
    header, bad, row = None, [], 0
    with open(path, encoding=encoding, newline="") as file:
        try:
            for fields in csv.reader(file):
                if not fields:  # blank line, which pandas skips as well
                    continue
                row += 1
                if header is None:
                    header = fields
                elif len(fields) != len(header):
                    bad.append(row)
        except csv.Error as error:
            raise H70FileError(f"not a regular CSV file after row {row}: {error}") from None
    if header is None:
        raise H70FileError("the file is empty")
    if bad:
        raise H70FileError(f"the header has {len(header)} fields, but not {_rows(bad)}")
    return header


def _find_columns(header: list[str], wanted: dict, required: dict) -> dict[str, int]:
    """Internal name -> position in the file. Case and surrounding spaces do not matter."""
    in_file = [name.strip().lower() for name in header]
    position, missing = {}, []
    for column, name in wanted.items():
        hits = [i for i, other in enumerate(in_file) if other == name.strip().lower()]
        if len(hits) > 1:
            raise H70FileError(f"the column {name} occurs {len(hits)} times")
        if hits:
            position[column] = hits[0]
        elif column in required:
            missing.append(name)
    if missing:
        raise H70FileError(f"missing columns: {', '.join(missing)}")
    return position


def _number(text: str) -> float:
    """The number, or nan. Accepts a decimal comma."""
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        return math.nan
    return value if math.isfinite(value) else math.nan


def _rows(rows, shown: int = 10) -> str:
    text = ", ".join(str(row) for row in rows[:shown])
    more = f" and {len(rows) - shown} more" if len(rows) > shown else ""
    return f"row{'s' if len(rows) > 1 else ''} {text}{more}"
