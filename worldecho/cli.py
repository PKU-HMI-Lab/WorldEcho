"""Public generation, evaluation and model interface checks."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="worldecho")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser(
        "evaluate", help="Score saved predictions and write the final summary"
    )
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--output", required=True, help="New output directory")
    generate = commands.add_parser("generate", help="Run an ACWM on generation-only inputs")
    generate.add_argument("--manifest", required=True)
    generate.add_argument("--model", required=True)
    generate.add_argument("--output", required=True, help="New output directory")
    check = commands.add_parser(
        "check-model", help="Check one real adapter call; this is not a benchmark score"
    )
    check.add_argument("--model", required=True)
    check.add_argument("--sample", required=True, help="Generation-only JSON request")
    args = parser.parse_args()
    from worldecho import pipeline

    if args.command == "evaluate":
        pipeline.evaluate(args.manifest, args.predictions, args.config, args.output)
    elif args.command == "generate":
        pipeline.generate(args.manifest, args.model, args.output)
    elif args.command == "check-model":
        pipeline.check_model(args.model, args.sample)
