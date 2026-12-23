"""Tests for the BNT answer rules (Phase 6, D2 and D3). All answers are made up."""
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
import yaml

from thesis_project.h70.answers import AnswerRules

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "h70.yaml").read_text(encoding="utf-8"))
SYNTHETIC_BNT = ROOT / "data" / "xlsx" / "sweBNT-syntheticData_v3.xlsx"

# picture, answer, status, answer word, reason under "tallberg"
TABLE = [
    ("penna", "En penna.", "correct", "penna", "target"),
    ("racket", "tennisracket tror jag", "correct", "tennisracket", "narrower"),
    ("penna", "två blyertspennor", "correct", "blyertspennor", "narrower"),
    ("kamel", "det är en dromedar", "correct", "dromedar", "listed"),
    ("sfinx", "sfinxen i egypten", "correct", "sfinxen", "inflected"),
    ("spalje", "en spaljé", "correct", "spalje", "target"),
    ("domino", "dominobrickor", "correct", "dominobrickor", "narrower"),
    ("gradskiva", "gradskiva", "correct", "gradskiva", "target"),
    ("lås", "ett lås på en dörr", "correct", "lås", "target"),
    ("bäver", "en råtta nej en bäver", "correct", "bäver", "target"),
    ("bäver", "en bäver eller nåt", "correct", "bäver", "target"),
    ("bäver", "en bäver eller en utter", "wrong", "utter", None),
    ("jordglob", "en glob", "wrong", "glob", None),
    ("lås", "blås", "wrong", "blås", None),
    ("passare", "en kompass till en båt", "wrong", "kompass", None),
    ("passare", "en sån man ritar cirklar med", "wrong", "cirklar", None),
    ("ok", "det är ett ok", "correct", "ok", "target"),
    ("ok", "ok jag vet inte", "dont_know", None, None),
    ("ok", "en krok", "wrong", "krok", None),
    ("pelikan", "jag vet inte vad den heter", "dont_know", None, None),
    ("pelikan", "NA", "no_answer", None, None),
    ("pelikan", "", "no_answer", None, None),
]


@pytest.mark.parametrize("picture, answer, status, word, reason", TABLE)
def test_table_tallberg(picture, answer, status, word, reason):
    got = AnswerRules(CFG, "tallberg").classify(answer, picture)
    assert (got.status, got.word, got.reason) == (status, word, reason)


@pytest.mark.parametrize("picture, answer, status, word, reason", TABLE)
def test_table_exact(picture, answer, status, word, reason):
    """Synonyms, narrower words and inflected forms become wrong, with the same answer word."""
    if reason not in ("target", None):
        status, reason = "wrong", None
    got = AnswerRules(CFG, "exact").classify(answer, picture)
    assert (got.status, got.word, got.reason) == (status, word, reason)


def test_unknown_scoring_is_refused():
    with pytest.raises(ValueError, match="unknown BNT scoring"):
        AnswerRules(CFG, "thesis")


def test_word_lists_do_not_overlap():
    """A name that is also a filler or cut word could never be the answer word."""
    bnt, cleaning = CFG["bnt"], CFG["cleaning"]
    names = set(bnt["pictures"])
    for part in ("accepted", "doubtful"):
        names |= {word for words in bnt[part].values() for word in words}
    for key in ("stop_words", "new_attempt", "cut_before"):
        assert not names & set(cleaning[key].split()), key


@pytest.mark.parametrize(
    "picture, word", [(p, w) for p, words in CFG["bnt"]["doubtful"].items() for w in words]
)
def test_doubtful_words_are_still_wrong(picture, word):
    assert AnswerRules(CFG, "tallberg").classify(word, picture).status == "wrong"


@pytest.mark.parametrize(
    "scoring, correct, wrong, dont_know", [("tallberg", 2064, 764, 172), ("exact", 1653, 1175, 172)]
)
def test_counts_on_the_synthetic_file(scoring, correct, wrong, dont_know):
    raw = pd.read_excel(SYNTHETIC_BNT, dtype=str, keep_default_na=False).head(30)
    rules = AnswerRules(CFG, scoring)
    counts = Counter(
        rules.classify(answer, picture.strip().lower()).status
        for user in raw.columns if user.startswith("User")
        for answer, picture in zip(raw[user], raw["Gold"])
    )
    assert counts == {"correct": correct, "wrong": wrong, "dont_know": dont_know}
