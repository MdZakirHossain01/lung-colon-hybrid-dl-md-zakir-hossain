"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lung_colon_hybrid", description=__doc__)
    parser.add_argument("--root", default=".", help="project root holding configs/")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the dataset and print its checksum")
    commands.add_parser("prepare", help="manifest, pixel cache, source groups and splits")
    commands.add_parser("validate", help="check the prepared manifest")
    train = commands.add_parser("train", help="train and test one run, or all")
    train.add_argument("--model", default="dual_cnn", help="run name, or 'all'")
    train.add_argument("--config", help="accepted for compatibility; configs/ is always read")
    train.add_argument("--skip-done", action="store_true", help="skip runs with a summary file")
    evaluate = commands.add_parser("evaluate", help="re-evaluate a saved checkpoint")
    evaluate.add_argument("--checkpoint", required=True)
    commands.add_parser("reduce", help="PCA and autoencoder branches")
    commands.add_parser("report", help="tables and figures")
    return parser


def run(args) -> None:
    from .config import load_config

    cfg = load_config(args.root)
    if args.command == "download":
        from .data import download

        dataset = cfg.project["dataset"]
        digest = download(dataset["download_url"], cfg.path(dataset["path"]), dataset["sha256"])
        print(digest)
    elif args.command == "prepare":
        from .prepare import prepare

        print(json.dumps(prepare(cfg), indent=2))
    elif args.command == "validate":
        from .prepare import load_manifest
        from .splits import leakage_check

        manifest, pixels, audit = load_manifest(cfg)
        missing = sorted(set(cfg.class_names) - set(manifest["class_name"]))
        check = leakage_check(manifest, manifest["split"])
        if missing or check["group_id_in_several_partitions"] or len(pixels) != len(manifest):
            raise ValueError(f"validation failed: missing={missing} leakage={check}")
        print(f"{len(manifest)} images, {audit['groups']['count']} source groups")
        print(json.dumps(check))
    elif args.command == "train":
        from .train import run_table, train_run

        runs = run_table(cfg)
        names = list(runs) if args.model == "all" else [args.model]
        for name in names:
            if name not in runs:
                raise ValueError(f"unknown run '{name}'; choose from {', '.join(runs)}")
            done = cfg.path("artifacts", "metrics", f"{name}_summary.json").is_file()
            if not (args.skip_done and done):
                train_run(cfg, name)
    elif args.command == "evaluate":
        from .train import evaluate_checkpoint

        summary = evaluate_checkpoint(cfg, cfg.path(args.checkpoint))
        print(json.dumps(summary, indent=2))
    elif args.command == "reduce":
        from .reductions import run_reductions

        run_reductions(cfg)
    else:
        from .plots import make_figures
        from .reporting import make_tables

        make_tables(cfg)
        make_figures(cfg)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
