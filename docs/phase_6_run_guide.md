# Run guide for the H70 file

For D. You run two commands, `check` and `run`, and send one folder to Fredrik.
The models run on the platform itself: no answer is sent anywhere.

Commands are for Linux and Mac. On Windows, write `py -3.12` for `python3.12`,
`venv\Scripts\python` for `venv/bin/python`, and `set` for `export`.

## 1. Install

You need Python 3.12, about 6 GB of disk, and the tagged version (`h70-v1`) of this
repository. In its folder:

```bash
python3.12 -m venv venv
venv/bin/python -m pip install -r requirements-h70.txt
venv/bin/python -m pip install --no-deps --no-build-isolation -e .
```

**No internet on the platform?** See the last section first.

## 2. Try it on invented data

```bash
venv/bin/python scripts/make_fake_h70file.py --n 200 --seed 42 --out fake.csv
venv/bin/python h70pipeline.py run --input fake.csv --out faketest
```

The first time, this downloads the models (3 GB). After that it takes two to three minutes.
Ignore warnings about `HF_TOKEN`.
It should end with *Closeness: 0.19 MoCA points per standard deviation (95% CI -0.30
to 0.67), p = 0.4481*. If the numbers differ, tell Fredrik before you go on.

## 3. Check the real file

```bash
export HF_HUB_OFFLINE=1
venv/bin/python h70pipeline.py check --input FILE --out h70out
```

From here on, nothing uses the internet. Each line says PASS, WARN or STOP. Send
`h70out/tables/check_report.md` to Fredrik. It has no answers and no IDs.

## 4. Review the answers

Open `h70out/keep_on_platform/review_answers.csv`: each answer, how many people gave it,
and whether it counts as correct. If Excel shows one column, use *Data > From Text/CSV*.

You may change two word lists in `configs/h70.yaml`, and nothing else:

- `accepted`: add a missing synonym or narrower word, e.g. `kam: [kammen, kammar, NEWWORD]`
- `stop_words`: add a filler word that was taken for an answer

Use single words in small letters. Then run `check` again. Do not send the changed file:
its new words come from people's answers.

## 5. Confirm two settings with Fredrik, before `run`

| Question | If yes | If no |
|---|---|---|
| Does `bnt_score` accept words like *tennisracket* for *racket*? | `--bnt-scoring tallberg` | `--bnt-scoring exact` |
| Does `MOCA` include the extra point for 12 years of education or less? | `--moca-education-point included` | `--moca-education-point not-included` |

If nobody knows, keep the first one. Fredrik writes down the choice and the reason.

## 6. Run, once

```bash
venv/bin/python h70pipeline.py run --input FILE --out h70out --bnt-scoring tallberg --moca-education-point included
```

Use the settings from step 5. Do not run it again with others: the tables already
include the alternatives.

## 7. Send and keep

- **Send** `h70out/tables/`. It has no IDs and no answers, and counts from 1 to 4 are
  shown as `<5`. Look through it first. In `05_pictures.csv` a hidden count can sometimes
  be worked out from the others in its row; check that H70's rules allow that.
- **Keep** `h70out/keep_on_platform/`. It has one row per person, with `LOPNR`.

**If it stops**, send Fredrik the STOP line and those below it. They have no answers or
IDs. Do not change the code.

## No internet on the platform

On a computer with internet, the same operating system and Python 3.12, do step 1, and then:

```bash
venv/bin/python -m pip download -r requirements-h70.txt -d wheels
export HF_HOME=models
```

Do step 2 there, which now puts the models in the folder `models`, and pack them with `tar cf models.tar models` (a plain copy can become
three times as large). Move the repository, `wheels` and `models.tar` to the platform, unpack
with `tar xf models.tar`, and install with:

```bash
python3.12 -m venv venv
venv/bin/python -m pip install --no-index --find-links wheels -r requirements-h70.txt
venv/bin/python -m pip install --no-index --no-deps --no-build-isolation -e .
export HF_HOME=models
export HF_HUB_OFFLINE=1
```

Then go on from step 2.
