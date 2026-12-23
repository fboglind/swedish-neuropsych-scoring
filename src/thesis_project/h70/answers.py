"""answers.py: decide what a spoken BNT answer counts as (Phase 6, D2 and D3)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Answer:
    status: str               # correct, wrong, dont_know or no_answer
    word: str | None          # the answer word
    content: tuple[str, ...]  # the whole answer: all content words, in order
    reason: str | None        # target, listed, inflected or narrower; None unless correct


def tokenise(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower().replace("é", "e").replace("è", "e")
    return re.findall(r"[a-zåäöü]+", text)


class AnswerRules:
    def __init__(self, cfg: dict, scoring: str = "tallberg"):
        if scoring not in ("tallberg", "exact"):
            raise ValueError(f"unknown BNT scoring: {scoring!r}")
        self.exact = scoring == "exact"
        bnt, cleaning = cfg["bnt"], cfg["cleaning"]
        self.accepted, self.endings = bnt["accepted"], bnt["endings"]
        self.prefix_ok = set(bnt["prefix_ok"])
        self.stop = set(cleaning["stop_words"].split())
        self.new_attempt = set(cleaning["new_attempt"].split())
        self.cut_before = set(cleaning["cut_before"].split())

    def _forms(self, word: str) -> set[str]:
        forms = {word} | {word + e for e in self.endings}
        if word.endswith("a"):
            forms |= {word[:-1] + "or", word[:-1] + "orna"}
        return forms

    def why_correct(self, word: str, picture: str) -> str | None:
        """Exact: only the target. Tallberg (2005): also a synonym or a narrower word."""
        if word == picture:
            return "target"
        if self.exact:
            return None
        listed = self.accepted.get(picture, [])
        names = [picture, *listed]
        if word in listed:
            return "listed"
        if any(word in self._forms(n) for n in names):
            return "inflected"
        for name in names:               # Swedish compounds: tennis + racket is a kind of racket
            if len(name) >= 3 and any(
                word.endswith(f) and len(word) - len(f) >= 3 for f in self._forms(name)
            ):
                return "narrower"
        if picture in self.prefix_ok and word.startswith(picture):
            return "narrower"
        return None

    def classify(self, answer: str, picture: str) -> Answer:
        tokens = tokenise(answer)
        if tokens in ([], ["na"]):
            return Answer("no_answer", None, (), None)
        if picture == "ok":              # "ok" is also a filler: keep it only last or after "ett"
            tokens = [t for i, t in enumerate(tokens)
                      if t != "ok" or i == len(tokens) - 1 or (i > 0 and tokens[i - 1] == "ett")]
        attempts: list[list[str]] = [[]]
        for t in tokens:
            if t in self.new_attempt:
                attempts.append([])
            else:
                attempts[-1].append(t)
        content = tuple(t for a in attempts for t in a if t not in self.stop)
        if not content:
            return Answer("dont_know", None, (), None)
        last = next(a for a in reversed(attempts) if any(t not in self.stop for t in a))
        hits = [t for t in last if t not in self.stop and self.why_correct(t, picture)]
        if hits:
            return Answer("correct", hits[-1], content, self.why_correct(hits[-1], picture))
        first = next(i for i, t in enumerate(last) if t not in self.stop)
        end = next((i for i in range(first + 1, len(last)) if last[i] in self.cut_before), len(last))
        word = [t for t in last[first:end] if t not in self.stop][-1]
        return Answer("wrong", word, content, None)
