# Running the H70 pipeline

Requires Python 3.12 and about 6 GB of disk. Tested on Linux.

## Install

```bash
python3.12 -m venv venv
venv/bin/python -m pip install -r requirements-h70.txt
venv/bin/python -m pip install --no-deps --no-build-isolation -e .
```

## Test on invented data

```bash
venv/bin/python scripts/make_fake_h70file.py --n 200 --seed 42 --out fake.csv
venv/bin/python h70pipeline.py run --input fake.csv --out faketest
```

The first run downloads the models (3 GB). Later runs take two to three minutes. Expected
result: *Closeness: 0.19 MoCA points per standard deviation (95% CI -0.30 to 0.67),
p = 0.4481*.

## Run on the real file

```bash
export HF_HUB_OFFLINE=1
venv/bin/python h70pipeline.py check --input FILE --out h70out
venv/bin/python h70pipeline.py run --input FILE --out h70out --bnt-scoring tallberg --moca-education-point included
```

`check` looks at the file without scoring it and marks each point PASS, WARN or STOP. Between
the two commands, the word lists `accepted` and `stop_words` in `configs/h70.yaml` can be
extended, based on `review_answers.csv`. `run` is done once.

| Setting | Values |
|---|---|
| `--bnt-scoring` | `tallberg` (default): synonyms and narrower words are correct. `exact`: only the target. |
| `--moca-education-point` | `included` (default) or `not-included`: whether `MOCA` has the extra point for 12 years of education or less. |

## Output

- `h70out/tables/`: summary tables without IDs or answers. Counts from 1 to 4 are shown as
  `<5`; in `05_pictures.csv` such a count can sometimes be worked out from its row.
- `h70out/keep_on_platform/`: answers and data on individuals. Stays on the platform, and so
  does a config with words added from real answers.

## Without internet

On a computer with internet, the same operating system and Python 3.12, install as above and
run:

```bash
venv/bin/python -m pip download -r requirements-h70.txt -d wheels
export HF_HOME=models
```

The test run then saves the models in `models`. Pack them with `tar cf models.tar models`, move
them to the platform with `wheels` and the repository, unpack, and install with:

```bash
python3.12 -m venv venv
venv/bin/python -m pip install --no-index --find-links wheels -r requirements-h70.txt
venv/bin/python -m pip install --no-index --no-deps --no-build-isolation -e .
export HF_HOME=models
export HF_HUB_OFFLINE=1
```
