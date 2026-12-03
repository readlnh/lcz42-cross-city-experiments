"""Local training, prediction, and optional test evaluation for the two final ensembles."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from lcz_ensemble.config import FAMILIES, load_config
from lcz_ensemble.run_state import resume_actions

ROOT = Path(__file__).resolve().parents[1]


def training_cache(run_dir: Path) -> Path:
    return run_dir.with_name(run_dir.name + "_sr_training_cache.h5")


def build_plan(args: argparse.Namespace) -> list[list[str]]:
    """Use the existing scientific entry points without altering their defaults."""
    plan = []

    def add(module, **flags):
        command = [sys.executable, "-m", module]
        for name, value in flags.items():
            command.extend(["--" + name.replace("_", "-"), str(value)])
        plan.append(command)

    run = args.run_dir
    if args.action == "train":
        cache = training_cache(run)
        if not args.resume:
            if args.family == "densenet":
                add("scripts.data.cache_sr_training", training_h5=args.data_dir / "training.h5",
                    source_root=args.sr_source_root, weights_root=args.sr_weights_root, output_h5=cache)
                add("scripts.data.prepare_run", family=args.family, data_dir=args.data_dir,
                    sr_cache_h5=cache, output_dir=run)
            else:
                add("scripts.data.prepare_run", family=args.family, data_dir=args.data_dir, output_dir=run)
        for member in args.config["members"]:
            name = member["id"]
            if args.member_id is not None and name != args.member_id:
                continue
            action = args.states.get(name, "start")
            if action == "skip":
                continue
            if args.family == "densenet":
                add("scripts.train.densenet", data_dir=args.data_dir, run_dir=run,
                    sr_cache_h5=cache, member_id=name, output_dir=run / name)
            else:
                add("scripts.train.dino_multichannel", data_dir=args.data_dir, run_dir=run,
                    model_dir=args.model_dir, member_id=name, output_dir=run / name)
            if action == "resume":
                plan[-1].append("--resume")
    elif args.family == "densenet":
        cache = args.output_dir.with_name(args.output_dir.name + "_sr_cache.h5")
        add("scripts.data.cache_sr_test", data_dir=args.data_dir, run_dir=run,
            source_root=args.sr_source_root, weights_root=args.sr_weights_root, output_h5=cache)
        add("scripts.eval.densenet", data_dir=args.data_dir, run_dir=run,
            sr_test_cache_h5=cache, output_dir=args.output_dir)
    else:
        add("scripts.eval.dino_multichannel", data_dir=args.data_dir,
            run_dir=run, model_dir=args.model_dir, output_dir=args.output_dir)
    return plan


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("train", "predict"):
        command = commands.add_parser(action, help=f"{action.capitalize()} one final ten-member ensemble")
        command.add_argument("--family", choices=FAMILIES, required=True)
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, help="Run directory; defaults depend on --family")
        command.add_argument("--model-dir", type=Path, help="DINO SAT-493M initialization directory")
        command.add_argument("--sr-source-root", type=Path, help="DenseNet SEN2SR source directory")
        command.add_argument("--sr-weights-root", type=Path, help="DenseNet SEN2SRLite weights directory")
        command.add_argument("--dry-run", action="store_true",
                             help="Print commands without reading data or running them")
        if action == "train":
            command.add_argument("--resume", action="store_true",
                                 help="Continue an existing ensemble; skip completed members after validation")
            command.add_argument("--member-id", help="Train or resume only this final member")
        if action == "predict":
            command.add_argument("--output-dir", type=Path,
                                 help="New prediction directory; defaults depend on --family")
    from scripts.eval.evaluate import add_arguments, run

    evaluation = commands.add_parser("evaluate", help="Optionally evaluate a family mean on CPU")
    add_arguments(evaluation)
    args = parser.parse_args(argv)
    if args.action == "evaluate":
        run(args)
        return
    if args.family == "densenet":
        if args.sr_source_root is None or args.sr_weights_root is None:
            parser.error("DenseNet requires --sr-source-root and --sr-weights-root")
        if args.model_dir is not None:
            parser.error("--model-dir is only used by DINO")
    elif args.model_dir is None:
        parser.error("DINO requires --model-dir")
    elif args.sr_source_root is not None or args.sr_weights_root is not None:
        parser.error("SR paths are only used by DenseNet")
    # Resolve caller paths before running subprocesses from the repository root.
    args.run_dir = args.run_dir or Path(f"outputs/{args.family}")
    if args.action == "predict":
        args.output_dir = args.output_dir or Path(f"outputs/{args.family}_predictions")
    for name in ("data_dir", "run_dir", "model_dir", "sr_source_root", "sr_weights_root", "output_dir"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, value.resolve())
    args.config = load_config(args.family)
    args.states = {}
    if args.action == "train":
        if args.member_id is not None and args.member_id not in {m["id"] for m in args.config["members"]}:
            parser.error("--member-id must be one of this ensemble's ten final members")
        if args.resume:
            args.states = resume_actions(args.config, args.run_dir, args.data_dir, args.model_dir,
                                         verify=not args.dry_run, only_member=args.member_id)
        elif args.run_dir.exists():
            parser.error("Run directory exists; add --resume to continue it or choose a new --run-dir")
    elif not args.dry_run:
        if not args.run_dir.is_dir():
            parser.error("--run-dir must contain a completed ensemble run")
        if args.output_dir.exists():
            parser.error("Choose a new --output-dir; predictions are not overwritten")
        from lcz_ensemble.config import check_run_records

        check_run_records(args.config, args.run_dir)
        missing = [m["id"] for m in args.config["members"] if not (args.run_dir / m["id"] / "final.pt").is_file()]
        if missing:
            parser.error("Prediction requires all ten final checkpoints; missing: " + ", ".join(missing))
    plan = build_plan(args)
    for command in plan:
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)
    if args.action == "train" and args.resume and not plan:
        print("All requested members are already complete.", flush=True)


if __name__ == "__main__":
    main()
