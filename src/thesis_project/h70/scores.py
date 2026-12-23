"""scores.py: what each answer counts as, and the scores per person (Phase 6, section 4)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..embeddings.encoder import Embedder, MockEmbedder, SentenceTransformerEmbedder
from ..lexical.word_frequency import WordFrequencyProvider
from ..scoring.graded_scorer import compute_cosine_similarity
from ..scoring.svf_scorer import score_svf
from .answers import AnswerRules
from .loader import H70FileError, h70Data

SCORINGS = ("tallberg", "exact")
SHORT_ANSWER = 3  # content words, for robustness check R7
SVF_COUNTS = ["total_words", "unique_words", "repetitions"]
SVF_MEASURES = ["mean_cluster_size", "switch_count", "pairwise_similarity_mean",
                "mean_word_frequency"]
ANSWER_COLUMNS = ["row", "picture", "answer", "whole_answer", "content_words", "reason",
                  *(f"{part}_{scoring}" for scoring in SCORINGS for part in ("status", "word"))]


def classify_answers(bnt: dict[int, list[str]], cfg: dict) -> pd.DataFrame:
    """One row per person and picture, classified under both settings of D2.

    ``reason`` says why an answer is correct under ``tallberg``; under ``exact``
    the only possible reason is that it is the target.
    """
    rules = {scoring: AnswerRules(cfg, scoring) for scoring in SCORINGS}
    rows = []
    for row, answers in bnt.items():
        for picture, answer in zip(cfg["bnt"]["pictures"], answers):
            got = {scoring: rule.classify(answer, picture) for scoring, rule in rules.items()}
            content = got["tallberg"].content
            rows.append([row, picture, answer, " ".join(content), len(content),
                         got["tallberg"].reason,
                         *(x for s in SCORINGS for x in (got[s].status, got[s].word))])
    return pd.DataFrame(rows, columns=ANSWER_COLUMNS)


def count_answers(answers: pd.DataFrame) -> pd.DataFrame:
    """Per person: dont_knows, and correct and wrong under both settings."""
    def count(mask: pd.Series) -> pd.Series:
        return mask.groupby(answers["row"]).sum()

    counts = {"dont_knows": count(answers["status_tallberg"].isin(["dont_know", "no_answer"]))}
    for scoring in SCORINGS:
        for status in ("correct", "wrong"):
            counts[f"{status}_{scoring}"] = count(answers[f"status_{scoring}"] == status)
    return pd.DataFrame(counts)


def count_words(svf: dict[int, list[str]]) -> pd.DataFrame:
    """Per person: animals said, and different animals said. Needs no model."""
    return pd.DataFrame(
        {"total_words": {row: len(words) for row, words in svf.items()},
         "unique_words": {row: len(set(words)) for row, words in svf.items()}}
    )


# ── Embeddings (D1, D4, D6) ──

class ModelMock(MockEmbedder):
    """Random vectors that differ between models, so that a mixed-up model shows in a mock run."""

    def __init__(self, label: str):
        super().__init__()
        self.label = label

    def embed(self, text: str) -> np.ndarray:
        return super().embed(f"{self.label}: {text}")


def load_embedder(model: dict, mock: bool) -> Embedder:
    """One model from the config, at its pinned revision and as float32."""
    if mock:
        return ModelMock(model["label"])
    try:
        return SentenceTransformerEmbedder(
            model["name"],
            prefix=model.get("prefix"),
            model_kwargs={"revision": model["revision"], "model_kwargs": {"dtype": "float32"}},
        )
    except Exception as error:  # no answer has been read by the model yet, so this is safe to show
        reason = (str(error).strip() or type(error).__name__).splitlines()[0]
        raise H70FileError(f"the model {model['label']} cannot be loaded: {reason}") from None


def add_similarities(answers: pd.DataFrame, embedder: Embedder, label: str) -> pd.DataFrame:
    """Similarity of each wrong answer to the picture's name; empty for all other answers.

    Two kinds: ``word`` (the answer word, which can differ between the settings
    of D2) and ``whole`` (all content words).
    """
    texts = {f"word_{s}_{label}": answers[f"word_{s}"].where(answers[f"status_{s}"] == "wrong")
             for s in SCORINGS}
    texts |= {f"whole_{s}_{label}": answers["whole_answer"].where(answers[f"status_{s}"] == "wrong")
              for s in SCORINGS}
    needed = {text for column in texts.values() for text in column.dropna()}
    needed = sorted(needed | set(answers["picture"]))  # sorted: the same batches in every run
    vectors = dict(zip(needed, embedder.embed_batch(needed))) if needed else {}

    @lru_cache(maxsize=None)
    def similarity(text: str, picture: str) -> float:
        return compute_cosine_similarity(vectors[text], vectors[picture])

    return answers.assign(**{
        f"similarity_{name}": [similarity(text, picture) if isinstance(text, str) else np.nan
                               for text, picture in zip(column, answers["picture"])]
        for name, column in texts.items()
    })


def centred(answers: pd.DataFrame, similarity: str) -> pd.Series:
    """Similarity minus the mean of all wrong answers to the same picture (D1, step 2)."""
    values = answers[similarity].dropna()
    return values - values.groupby(answers["picture"]).transform("mean")


def closeness(answers: pd.DataFrame, similarity: str) -> pd.Series:
    """Per person, the mean centred similarity of the wrong answers; 0 without any (D1, step 3)."""
    mean = centred(answers, similarity).groupby(answers["row"]).mean()
    return mean.reindex(answers["row"].unique(), fill_value=0.0)


def graded(answers: pd.DataFrame, scoring: str, label: str) -> pd.Series:
    """Correct 1, don't-know 0, wrong its similarity: the mean over all pictures (D4)."""
    correct = (answers[f"status_{scoring}"] == "correct").astype(float)
    score = answers[f"similarity_word_{scoring}_{label}"].fillna(correct)
    return score.groupby(answers["row"]).mean()


def score_animals(svf: dict[int, list[str]], embedder: Embedder, cfg: dict) -> pd.DataFrame:
    """Per person, the SVF scores of the thesis (D8). ``embedder`` is the main model."""
    distinct = sorted({word for words in svf.values() for word in words})
    if distinct:
        embedder.embed_batch(distinct)  # fills its cache, with the same batches in every run
    frequency = WordFrequencyProvider(source=cfg["svf"]["frequency_source"])
    scores = {row: score_svf(words, embedder, threshold=cfg["svf"]["cluster_threshold"],
                             frequency_provider=frequency) for row, words in svf.items()}
    table = pd.DataFrame.from_dict(scores, orient="index")[[*SVF_COUNTS, *SVF_MEASURES]]
    # score_svf counts 0 switches for an empty list, but there is nothing to measure.
    return table.assign(switch_count=table["switch_count"].where(table["total_words"] > 0))


def score_people(data: h70Data, answers: pd.DataFrame, animals: pd.DataFrame,
                 labels: list[str]) -> pd.DataFrame:
    """One row per person. The first label is the main model.

    ``answers`` has the similarities of every model in ``labels``, and
    ``animals`` is the result of ``score_animals``. Closeness
    columns are named ``closeness_KIND_SCORING_MODEL``; kind is word, whole or
    short (answer word, only answers with at most three content words).
    People without usable BNT answers have empty BNT columns.
    """
    people = data.persons.copy()
    people["moca_plus_point"] = (people["moca"] + people["edu_le12"]).clip(upper=30)  # D5
    short = answers[answers["content_words"] <= SHORT_ANSWER]
    columns = {f"graded_{s}": graded(answers, s, labels[0]) for s in SCORINGS}
    for label in labels:
        for s in SCORINGS:
            word = f"similarity_word_{s}_{label}"
            columns[f"closeness_word_{s}_{label}"] = closeness(answers, word)
            columns[f"closeness_whole_{s}_{label}"] = closeness(
                answers, f"similarity_whole_{s}_{label}")
            columns[f"closeness_short_{s}_{label}"] = closeness(short, word).reindex(
                answers["row"].unique(), fill_value=0.0)
    return people.join(count_answers(answers)).join(pd.DataFrame(columns)).join(animals)
