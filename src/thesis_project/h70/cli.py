"""cli.py: the command line of the H70 pipeline (Phase 6).

    python h70pipeline.py check --input FILE --out h70out      # needs no model
    python h70pipeline.py run   --input FILE --out h70out

Nothing printed here contains answers or IDs.
"""
from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path

import yaml

from .analysis import (
    Settings,
    agreement_table,
    group_table,
    main_test,
    picture_table,
    robustness_table,
    sample_table,
    score_table,
    svf_table,
)
from .answers import tokenise
from .loader import H70FileError, read_h70file
from .prediction import prediction_table
from .report import (
    check_report,
    for_sending,
    main_result,
    review_table,
    send_groups,
    send_pictures,
    send_scores,
    summary,
    write_csv,
    write_manifest,
)
from .scores import (
    SCORINGS,
    add_similarities,
    classify_answers,
    load_embedder,
    score_animals,
    score_people,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "h70.yaml"
COVARIATES = ("female", "edu", "edu_le12", "age")


def build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--input", type=Path, required=True, help="the H70 file")
    shared.add_argument("--out", type=Path, default=Path("h70out"), help="output folder")
    shared.add_argument("--bnt-scoring", choices=SCORINGS,
                        help="what counts as a correct BNT answer (default: from the config)")
    shared.add_argument("--moca-education-point", choices=["included", "not-included"],
                        help="does MOCA already include the extra point for 12 years of "
                             "education or less? (default: from the config)")
    shared.add_argument("--mock", action="store_true",
                        help="random embeddings, no download; every output says MOCK")
    shared.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    shared.add_argument("--encoding", default="utf-8-sig", help="encoding of the input file")

    parser = argparse.ArgumentParser(prog="h70pipeline.py", description="BNT and SVF on the H70 file")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", parents=[shared],
                        help="look at the file before anything is scored").set_defaults(run=check)
    scoring = commands.add_parser("run", parents=[shared], help="score the file and run every test")
    scoring.add_argument("--covariates", nargs="+", choices=COVARIATES,
                         help="covariates of the main test (default: from the config)")
    scoring.add_argument("--models", nargs="+", metavar="LABEL",
                         help="only these models from the config; the main one is always included")
    scoring.set_defaults(run=run)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Exit code 0 if the command finished, 1 if something says STOP."""
    parser = build_parser()
    args = parser.parse_args(argv)
    for path in (args.input, args.config):
        if not path.is_file():
            parser.error(f"no such file: {path}")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s", force=True)
    try:
        cfg = load_config(args.config)
        args.bnt_scoring = args.bnt_scoring or cfg["analysis"]["bnt_scoring"]
        args.moca_education_point = (
            args.moca_education_point or cfg["analysis"]["moca_education_point"])
        return args.run(args, cfg)
    except H70FileError as error:
        print(f"STOP: {error}", file=sys.stderr)
    except Exception as error:  # its message could quote an answer, so only say where it happened
        print(f"STOP: unexpected {type(error).__name__} in:",
              file=sys.stderr)
        for frame in traceback.extract_tb(error.__traceback__):
            print(f"  {Path(frame.filename).name}:{frame.lineno} in {frame.name}", file=sys.stderr)
    return 1


def check(args: argparse.Namespace, cfg: dict) -> int:
    data = read_h70file(args.input, cfg, args.encoding)
    answers = classify_answers(data.bnt, cfg)
    text, checks = check_report(data, answers, cfg, scoring=args.bnt_scoring,
                                education_point=args.moca_education_point, mock=args.mock)
    tables, keep = output_folders(args.out)
    (tables / "check_report.md").write_text(text, encoding="utf-8")
    write_csv(review_table(answers, cfg["bnt"]["pictures"]), keep / "review_answers.csv",
              mock=args.mock, excel=True)

    for status, name, detail in checks:
        print(f"{status:4}  {name.strip('`')}: {detail.replace('`', '')}")
    print(f"\nReport:            {tables / 'check_report.md'}")
    print(f"Answers to review: {keep / 'review_answers.csv'} (stays on the platform)")
    return int(any(status == "STOP" for status, _, _ in checks))


def run(args: argparse.Namespace, cfg: dict) -> int:
    settings = Settings(
        scoring=args.bnt_scoring,
        education_point=args.moca_education_point,
        covariates=tuple(args.covariates or cfg["analysis"]["covariates"]),
        models=chosen_models(cfg, args.models),
        min_persons=cfg["analysis"]["min_persons"],
    )
    small = cfg["analysis"]["small_cell"]
    data = read_h70file(args.input, cfg, args.encoding)
    answers = classify_answers(data.bnt, cfg)
    for model in cfg["models"]:
        if model["label"] in settings.models:
            print(f"Similarities with {model['label']}{' (MOCK)' if args.mock else ''} ...")
            embedder = load_embedder(model, args.mock)
            answers = add_similarities(answers, embedder, model["label"])
            if model["label"] == settings.models[0]:
                animals = score_animals(data.svf, embedder, cfg)
    people = score_people(data, answers, animals, list(settings.models))
    main_table = main_test(people, settings)
    robustness = robustness_table(answers, people, settings, [m["label"] for m in cfg["models"]])
    print("Predicting MoCA and MMSE ...")
    prediction = prediction_table(people, settings, cfg["seed"])
    groups = group_table(people, settings, small)
    names = {**cfg["columns"], **cfg["optional_columns"]}

    sent = {
        "01_sample": for_sending(sample_table(data, people, settings, names), small),
        "02_scores": send_scores(score_table(people, settings), small),
        "03_main_test": for_sending(main_table, small),
        "04_robustness": for_sending(robustness, small),
        "05_pictures": send_pictures(
            picture_table(answers, settings.models, cfg["bnt"]["pictures"]), small),
        "06_svf": for_sending(svf_table(people, settings), small),
        "07_agreement": for_sending(agreement_table(people), small),
        "08_prediction": for_sending(prediction, small),
    }
    if groups is not None:
        sent["09_groups"] = send_groups(groups, small)
    tables, keep = output_folders(args.out)
    for name, table in sent.items():
        write_csv(table, tables / f"{name}.csv", mock=args.mock)
    (tables / "summary.md").write_text(
        summary(main_table, robustness, data, settings, mock=args.mock, small=small),
        encoding="utf-8")
    write_manifest(tables / "manifest.json", cfg, args.config, settings, encoding=args.encoding,
                   mock=args.mock)
    write_csv(people.rename(columns={"person_id": cfg["columns"]["person_id"]})
              .rename_axis("row").reset_index(), keep / "person_scores.csv", mock=args.mock, excel=True)
    write_csv(answers, keep / "answers_scored.csv", mock=args.mock, excel=True)

    print(f"\n{'MOCK, the numbers mean nothing. ' if args.mock else ''}"
          f"{main_result(main_table, settings.min_persons, small)}")
    print(f"\nSummary tables:    {tables}\nIndividual data:   {keep} (stays on the platform)")
    return 0


def chosen_models(cfg: dict, wanted: list[str] | None) -> tuple[str, ...]:
    """Labels in the order of the config. The first one is the main model and always included."""
    labels = [model["label"] for model in cfg["models"]]
    unknown = sorted(set(wanted or []) - set(labels))
    if unknown:
        raise H70FileError(f"unknown model {', '.join(unknown)}; the config has {', '.join(labels)}")
    return tuple(x for x in labels if wanted is None or x == labels[0] or x in wanted)


def output_folders(out: Path) -> tuple[Path, Path]:
    """tables/ holds summaries, keep_on_platform/ holds answers and data on individuals."""
    folders = out / "tables", out / "keep_on_platform"
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    return folders


def load_config(path: Path) -> dict:
    """The config, once its word lists are sound: they are edited by hand after ``check`` (D9).

    A word that can never match (capitals, two words, é) would otherwise have no
    effect and no error.
    """
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise H70FileError(f"{path.name} is not valid YAML: {error}") from None
    pictures = cfg["bnt"]["pictures"]
    names = list(pictures)
    for part in ("accepted", "doubtful"):
        for picture, words in cfg["bnt"][part].items():
            if picture not in pictures:
                raise H70FileError(f"{path.name}: {picture} under {part} is not a picture")
            if not isinstance(words, list):
                raise H70FileError(f"{path.name}: write [word, word] for {picture} under {part}")
            names += words
    fillers = [word for key in ("stop_words", "new_attempt", "cut_before")
               for word in cfg["cleaning"][key].split()]
    unusable = [word for word in names + fillers
                if not isinstance(word, str) or tokenise(word) != [word]]
    if unusable:
        raise H70FileError(f"{path.name}: not a single word in small letters a-ö: {unusable}")
    both = sorted(set(names) & set(fillers))
    if both:
        raise H70FileError(f"{path.name}: both a picture word and a filler word: {both}")
    return cfg
