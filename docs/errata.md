# Errata

Errors found after submission in the thesis *Embedding-Based Graded Scoring of Paraphasic
Errors in Neuropsychological Language Tests* (submitted June 2026). Found on 2026-12-27
by running the repository from a fresh clone and comparing the output with the thesis.

None of them changes a conclusion. `bnt_pipeline.py` is left as it was, bug included, so
that it still reproduces the thesis. The submitted version has the tag `thesis-submission`.

## 1. *gradskiva* is always scored as wrong

**The bug.** `normalize_response()` in `bnt_pipeline.py` removes hedges at the end of an
answer, such as *va* in *kamel va*. The pattern does not require a space before the hedge,
so *gradskiva* becomes *gradski* and no longer matches the target. All 48 correct answers
are affected: they get 0 in binary scoring, and the similarity between *gradski* and
*gradskiva* in graded scoring (0.70 with Swedish SBERT). No other answer is affected.

The corrected values below give these 48 answers the score 1.

**Section 3.2, BNT answers**

| | Thesis | Corrected |
|---|---|---|
| Exact matches | 1,514 (50.5%) | 1,562 (52.1%) |
| Non-responses | 155 (5.2%) | 155 (5.2%) |
| Scored with embeddings | 1,331 (44.4%) | 1,283 (42.8%) |
| Unique strings among these | 269 | 268 |

**Table 4.1, group means (Swedish SBERT)**

| Group | Binary, thesis | Binary, corrected | Graded (SD), thesis | Graded (SD), corrected |
|---|---|---|---|---|
| HC | 0.599 | 0.620 | 0.889 (0.072) | 0.895 (0.075) |
| MCI | 0.509 | 0.524 | 0.830 (0.101) | 0.835 (0.103) |
| non-AD | 0.479 | 0.491 | 0.812 (0.115) | 0.815 (0.118) |
| AD | 0.409 | 0.425 | 0.723 (0.214) | 0.728 (0.217) |

**Table 4.2, model comparison** (also quoted in Sections 4.1.2 and 5.2)

| Model | H (p), thesis | H (p), corrected | d HC–AD, thesis | d HC–AD, corrected | SD AD, thesis | SD AD, corrected |
|---|---|---|---|---|---|---|
| KB-BERT ([CLS]) | 7.07 (0.070) | 7.08 (0.069) | 1.00 | 1.00 | 0.189 | 0.189 |
| Swedish SBERT | 12.56 (0.006) | 12.66 (0.005) | 1.10 | 1.10 | 0.214 | 0.217 |
| Multilingual E5-large | 10.43 (0.015) | 10.34 (0.016) | 1.04 | 1.04 | 0.189 | 0.189 |
| Qwen3-Embedding-0.6B | 9.75 (0.021) | 9.46 (0.024) | 1.02 | 1.01 | 0.222 | 0.224 |
| EmbeddingGemma-300M | 9.27 (0.026) | 9.23 (0.026) | 1.04 | 1.04 | 0.195 | 0.196 |
| Binary | 5.20 (0.158) | 5.15 (0.161) | 0.79 | 0.79 | 0.234 | 0.242 |

**Table F.2, Cohen's d (Swedish SBERT)**

| Comparison | Graded, thesis | Graded, corrected | Binary, thesis | Binary, corrected |
|---|---|---|---|---|
| HC vs. MCI | 0.66 | 0.66 | 0.38 | 0.39 |
| HC vs. non-AD | 0.80 | 0.81 | 0.47 | 0.49 |
| HC vs. AD | 1.10 | 1.10 | 0.79 | 0.79 |
| MCI vs. non-AD | 0.17 | 0.17 | 0.12 | 0.13 |
| MCI vs. AD | 0.69 | 0.68 | 0.43 | 0.41 |
| non-AD vs. AD | 0.54 | 0.52 | 0.28 | 0.26 |

The same four of the five models are significant at α = 0.05, binary scoring is still not,
and Swedish SBERT is still the strongest model. Figure 4.1 shifts slightly.

**SQ3.** Section 3.5.6 says that exact matches were excluded from the 200 rated pairs. One
of them, *gradskiva* → *gradskiva*, is an exact match that was included because of the bug.
Without it, ρ for Swedish SBERT is still 0.67 (Table 4.6). The sample was not drawn again.

SVF, FAS and the MMSE regressions do not use this code. The H70 pipeline has its own
normalisation, which handles *gradskiva* correctly.

## 2. Wrong example in Section 3.4.1

Section 3.4.1 gives *räddningshelikopter* for *helikopter* as an example of an answer that
counts as an exact match because it ends with the target word. It does not count as one.
The rule compares the last *word* of the answer with the target, and a compound is a single
word. *Räddningshelikopter* gets 0 in binary scoring and its cosine similarity, 0.87 with
Swedish SBERT, in graded scoring.

This is the intended behaviour: compounds are not exact matches. The rule in Section 3.2
and the results are right, only the example is wrong. A correct example is *bäddad säng*
for *säng*.

## 3. Smaller errors

| Where | Thesis | Correct |
|---|---|---|
| Table 3.1, SVF total responses | 1,776 | 1,484 |
| Table 3.1, FAS response structure; Table E.1 (c) | up to 17 triplets; 17 rows | 16 |
| Table 3.1, MMSE mean (BNT / SVF / FAS) | 24.2 / 24.2 / 23.2 | 24.5 / 24.7 / 23.5 |
| Table F.1, MMSE, column "all" (BNT / SVF / FAS) | 24.2 ± 3.2 / 24.2 ± 3.0 / 23.2 ± 3.1 | 24.5 ± 3.2 / 24.7 ± 3.2 / 23.5 ± 3.3 |
| Section 3.2, SVF normalisation | definite suffixes are handled (*tumlaren* → *tumlare*) | They are not. The 20 *tumlaren*, from 19 participants, are scored as written. |
| Section 3.5.5, FAS features | valid words per letter, proper nouns, letter asymmetry | word count, mean cluster size, number of switches and mean word frequency, as in Section 4.4 |
| Appendix B, versions | pinned in `pyproject.toml` | `pyproject.toml` does not pin versions. |
| Appendix B, random seeds | fixed in the configuration files | They are set in the code: `scripts/*_linz_regression.py` (`--random-seed`, default 42), `sq3_sampling.py` and `sq3_agreement.py`. |

The group columns of Table F.1 are correct, and no analysis uses the overall MMSE means.

With the package versions that `pip install -e .` gave on 2026-12-27 (among them torch
2.16.0 and transformers 5.27.1), the pipelines gave the thesis results for BNT (KB-BERT and
Swedish SBERT), SVF, FAS and the MMSE regressions.
