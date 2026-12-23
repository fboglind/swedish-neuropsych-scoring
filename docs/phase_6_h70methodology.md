# Phase 6 — H70: Closeness of Naming Errors and MoCA

Methodology note for the run on the H70 file (BNT, SVF, MMSE, MoCA). Companion to
`phase_5_sq3_methodology.md`. Everything below is fixed before the real file is
scored; later changes are recorded with date and reason in the deviations log at
the end.

**Who does what.** F is the main author, who never sees the data. D is the
supervisor, who runs the pipeline on H70's closed platform, following
`phase_6_run_guide.md`, and sends back summary tables. This repository holds no
H70 data.

**The question.** Do embeddings of wrong BNT answers say something about cognition
(MoCA) that the ordinary BNT score and the number of don't-knows do not?

## 1. Decisions

"Section 3" in D3 means section 3 of the phase instructions; the code is
`src/thesis_project/h70/answers.py`. The same text is in the docstring of
`analysis.py`.

### D1. Main test

```
MoCA ~ sex + education + education_12_or_less + age + ordinary_score + dont_knows + closeness
```

One row per person, ordinary least squares, HC3 standard errors (robust to unequal spread). The test is the closeness term, two-sided, alpha = 0.05. Closeness is standardised, so its estimate is MoCA points per standard deviation.

Closeness is computed like this:

1. For each wrong answer, take the cosine similarity between the answer word and the picture's name.
2. Subtract the mean similarity of all wrong answers to that picture, because some pictures invite closer errors than others.
3. Average over the person's wrong answers. People without wrong answers get 0.

Why the graded score itself is not tested: once the ordinary score is in the model, the graded score also carries the number of don't-knows, because they score 0. That test can come out positive only because people with low MoCA say "vet inte" more often. In a planning simulation with 200 people where only don't-knows mattered, it did so 83% of the time, and the test above 3%.

Report the estimate, 95% CI, p, added R², N, and the smallest effect the test could detect with 80% power (2.8 times the standard error). Report the same numbers if the result is not significant.

### D2. What counts as correct

There are two settings:

| `--bnt-scoring` | Correct answers | Ordinary score in D1 |
|---|---|---|
| `tallberg` (default) | the target, a synonym or a narrower word | `bnt_score` from the file |
| `exact` | only the target, as in the thesis | our own exact count |

The setting decides which answers are wrong, and so which answers enter closeness. The ordinary score follows it, so that both sides of the test use the same definition. Every run reports the other setting as well (R12).

**`tallberg`** follows the published Swedish norms (Tallberg 2005). Narrower words such as *tennisracket* for *racket* and *dromedar* for *kamel* are correct. Broader and neighbouring words are wrong (*glob* for *jordglob*). This matters: of her 111 healthy adults, 56 named the racket with a narrower word and 55 with the target. Her paper gives rules, not a full list of accepted words, so the paper should call this scoring "following Tallberg", not "Tallberg's scoring".

It is a list per picture plus one rule: a compound that ends in the target, with at least three letters before it, is a narrower word. Definite and plural forms count as the same word. There is no fuzzy spelling match, because Tallberg counts sound errors as wrong.

**`exact`** is there for comparison with the thesis. Synonyms, narrower words and inflected forms are wrong and get their similarity. The definition of a correct word is the thesis's, but the answer cleaning is the new one (D3), so the counts are not identical to the thesis: on the synthetic file it finds 1,653 correct answers where the thesis found 1,514. Closeness also means something slightly different here, because a person who prefers narrower words gets more "wrong" answers.

**Who decides.** D confirms the setting after `check` and before `run`, so without having seen any result (D9). The question to settle is how `bnt_score` was made. If it accepts words such as *tennisracket*, keep `tallberg`. If it accepts only the exact word, use `exact`. If nobody knows, keep the default.

### D3. Long answers

People talk while they name pictures. The answer word is found in four steps:

1. Remove filler words (`stop_words` in the config).
2. Words such as *nej* and *eller* start a new attempt. Only the last attempt with a content word counts, because Tallberg scores the final word choice.
3. If that attempt contains a correct word (D2), the answer is correct.
4. Otherwise the answer word is the last content word before the first word in `cut_before`, such as a preposition or *som*: *kompass* in "en kompass till en båt".

`answers.py` in section 3 is the exact definition. It was fixed on four fictional rows and made-up answers, so it will sometimes pick the wrong word in real speech. The review in D9 is there to catch that. The whole answer is embedded as well and reported in D7.

### D4. Graded score

Correct = 1.0, don't-know = 0, wrong = cosine similarity, with negative values set to 0. The score is the mean over the 30 pictures. It is computed under both settings of D2:

- `graded_tallberg`: synonyms and narrower words are correct, so they get 1.0.
- `graded_exact`: 1.0 only for the exact target, as in the thesis.

The difference matters: in the thesis data Swedish SBERT gives *dromedar* 0.42 against *kamel*, while the error *utter* gets 0.89 against *bäver*. Both scores are descriptive here and are not part of D1.

### D5. MoCA, education and sex

The official MoCA total includes 1 extra point for 12 years of education or less, up to the maximum of 30. It has no correction for sex. We do not know yet which total the file holds, so there is a flag:

- `--moca-education-point included` (default): use `MOCA` as it is.
- `--moca-education-point not-included`: add 1 point where `EDU` is 12 or less, up to 30.

The default follows the official instructions, but it is an assumption: Borland et al. (2017), the Swedish norms, analysed totals without the point. The term `education_12_or_less` in D1 (`edu_le12` in the code) takes care of most of this. With it, the closeness estimate is the same under both settings, except through people who are already at 30.

Sex, education and age are covariates because all three predicted MoCA in the Swedish norms. Age also covers the case that the file turns out to be a mixed-age patient sample. `--covariates` changes the set.

### D6. Models

| Label | Role | Input text |
|---|---|---|
| Swedish-SBERT | main model, used for everything | the word as it is |
| Saga-v1 | BNT closeness only | with the prompt its model page gives for semantic similarity |
| Saga-v2 | BNT closeness only | the word as it is |

Revisions are pinned in the config. No model is added, dropped or re-prompted after the freeze.

### D7. Robustness table

Each row repeats D1 with one change. The main test decides; the table is reported in full whatever it shows.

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

- **SVF.** `MoCA ~ covariates + svf_score + measure`, once each for `mean_cluster_size`, `switch_count`, `pairwise_similarity_mean` and `mean_word_frequency`, with Holm correction over the four. Thesis settings: Swedish SBERT, threshold 0.45, no re-calibration. In the synthetic data the cluster measures added nothing beyond word count; this asks the same question of real data.
- **Prediction of MoCA and MMSE.** Ridge and SVR with the parameter grids in `scripts/svf_linz_regression.py`, 5-fold cross-validation repeated 10 times, scaling and tuning inside the folds, no correlation filter. Feature sets: A = covariates; B = A + ordinary score + `svf_score`; C = B + don't-knows, closeness and the four SVF measures. Report the MAE of each set next to the MAE of always predicting the training mean, and C minus B with a 95% CI from 1,000 bootstrap samples of people.
- **Groups**, only if `Kategori` is in the file: group means, Kruskal-Wallis, and HC against AD effect sizes for the main scores, as in the thesis.

### D9. Check, freeze, run once

1. F commits code, config and methodology note, and tags the commit (suggested: `h70-v1`) before D starts.
2. D runs `check`. It reports counts only and must not compute any relation between BNT or SVF and MMSE or MoCA.
3. D reads `review_answers.csv` (answers and how many people gave them, no IDs, no test scores) and adds missing synonyms or filler words to `configs/h70.yaml` on the platform.
4. D confirms the two settings that depend on how the file was made, `--bnt-scoring` (D2) and `--moca-education-point` (D5). F writes them in the methodology note, with the reason. Nothing else may change after the tag.
5. D runs `run`, once. A rerun because of a bug is logged with date and reason in the methodology note.

## 2. Details settled while building the code

These are not covered by D1 to D9. All were settled on synthetic data.

**Reading the file**
- MMSE and MoCA outside 0–30, `EDU` outside 0–30 and `AGE` outside 0–120 count as
  missing. `check` reports how many there were.
- A person without exactly 30 BNT answers, or with only `NA`, has no BNT scores. If
  more than 5% of the rows do not have 30 answers, the program stops.
- `PROBNR` is never read.
- Besides the two pictures that can stop `check`, it warns if any picture is called
  by another picture's name more often than by its own. The order of the pictures is
  then probably not the one in the config.

**The tests**
- A regression uses everyone who has all the values it needs, so N can differ
  between the rows of D7. With fewer than 30 people it is not run.
- The picture means in D1, step 2, are taken over all wrong answers in the file.
- R5 leaves out both age and `education_12_or_less`.
- In the SVF tests each measure is standardised, as closeness is in D1. A person
  without any animals has no value for the measures, including `switch_count`.

**Prediction (table 08)**
- Sets A, B and C are compared on the same people, those with every value in C, and on
  the same folds. The folds are shuffled, not balanced on diagnosis as in the thesis,
  because the file may have no diagnosis. Tuning uses 3 inner folds, as in the thesis.
- A person's error is the mean absolute error over the 10 repeats. The interval for C
  minus B resamples people and does not fit the models again.
- The picture means behind closeness are taken over everyone, so also over held-out
  people. They do not use MoCA or MMSE.
- The main test decides, not this table. In simulations made before the freeze (200
  people, Ridge, 2 repeats, 400 samples per setting) the interval never showed a gain
  when there was none, but it showed a real effect of 0.5 MoCA points per standard
  deviation in only 5% of the samples. "C is not better than B" is therefore no
  evidence against closeness.

**The tables**
- Tables 01 and 02 describe the people in the main test. Table 09 uses everyone with
  a diagnosis.
- A count from 1 to 4 is shown as `<5`, and numbers resting on fewer than 5 people are
  left empty. Diagnosis groups of fewer than 5 people are left out of table 09.

**Versions.** `requirements-h70.txt` has the exact package versions. With them, all
three models load at the revisions in the config, and Swedish SBERT gives the eight
reference similarities of the thesis within 0.002 (checked 2026-12-23).

## 3. Settings confirmed by D

Filled in by F after `check` and before `run` (D9, step 4).

| Setting | Value | Reason | Date |
|---|---|---|---|
| `--bnt-scoring` | | | |
| `--moca-education-point` | | | |

## 4. Deviations log

> Any deviation from this note after the freeze must be recorded here, with date and
> reason. Empty at the time of writing.

---

*Date: 2026-12-23. Frozen when the commit is tagged (D9, step 1).*
*Author: Fredrik Boglind. Companion to `phase_5_sq3_methodology.md`.*
