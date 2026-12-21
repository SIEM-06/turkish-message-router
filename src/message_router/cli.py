"""Command line interface: ``message-router train | predict | evaluate | ablation | serve``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from message_router import __version__
from message_router.labels import AUTO

DEFAULT_MODEL = Path(os.environ.get("MESSAGE_ROUTER_MODEL", "models/router.joblib"))


def _add_common(parser: argparse.ArgumentParser, *, data: bool = False) -> None:
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="path of the model artefact"
    )
    if data:
        parser.add_argument("--data-dir", type=Path, default=Path("data"))
        parser.add_argument("--reports-dir", type=Path, default=Path("reports"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="message-router",
        description="Route short Turkish messages to the right unit, or to a human.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ablation = sub.add_parser("ablation", help="cross-validate all preprocessing/model variants")
    p_ablation.add_argument("--data-dir", type=Path, default=Path("data"))
    p_ablation.add_argument("--reports-dir", type=Path, default=Path("reports"))
    p_ablation.add_argument("--jobs", type=int, default=-1, help="parallel workers")

    p_train = sub.add_parser("train", help="fit the router and pick the abstention threshold")
    _add_common(p_train, data=True)
    p_train.add_argument(
        "--from-ablation",
        type=Path,
        default=None,
        help="use the configuration selected in this ablation.json",
    )
    p_train.add_argument(
        "--features",
        choices=["word", "prefix5", "snowball", "char", "snowball+char"],
        default=None,
    )
    p_train.add_argument("--classifier", choices=["logreg", "svm"], default=None)
    p_train.add_argument("--no-fold", action="store_true", help="disable diacritic folding")
    p_train.add_argument(
        "--target-risk",
        type=float,
        default=0.05,
        help="largest share of wrong automatic answers tolerated on validation data",
    )
    p_train.add_argument("--no-report", action="store_true", help="do not write training.json")

    p_predict = sub.add_parser("predict", help="route one or more messages")
    _add_common(p_predict)
    p_predict.add_argument("text", nargs="+", help="message(s) to route")
    p_predict.add_argument("--json", action="store_true", help="print the full JSON result")

    p_eval = sub.add_parser("evaluate", help="score the saved model on the held-out test data")
    _add_common(p_eval, data=True)
    p_eval.add_argument("--no-figures", action="store_true", help="skip matplotlib figures")

    p_serve = sub.add_parser("serve", help="start the HTTP API and web UI")
    _add_common(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    return parser


def _cmd_ablation(args: argparse.Namespace) -> int:
    from message_router.experiments import run_ablation

    result = run_ablation(args.data_dir, args.reports_dir, n_jobs=args.jobs)
    for row in result["results"]:
        print(
            f"{row['name']:<28} CV macro-F1 {row['cv_macro_f1_mean']:.3f} "
            f"± {row['cv_macro_f1_std']:.3f}"
        )
    print(f"selected: {result['selected_name']}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from message_router.experiments import config_from_ablation, train_router
    from message_router.model import ModelConfig

    if args.from_ablation is not None:
        config = config_from_ablation(args.from_ablation)
    else:
        default = ModelConfig()
        config = ModelConfig(
            features=args.features or default.features,
            fold=not args.no_fold,
            classifier=args.classifier or default.classifier,
        )
    reports_dir = None if args.no_report else args.reports_dir
    model = train_router(args.data_dir, args.model, reports_dir, config, args.target_risk)
    validation = model.metadata["threshold_selection"]["validation"]
    print(f"trained {config.name} on {model.metadata['n_train']} messages -> {args.model}")
    print(
        f"threshold {model.threshold:.3f} "
        f"(validation: coverage {validation['coverage']:.3f}, risk {validation['risk']:.3f})"
    )
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from message_router.model import RouterModel

    model = RouterModel.load(args.model)
    for text in args.text:
        result = model.route(text).to_dict()
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
            continue
        target = result["unit"] if result["decision"] == AUTO else "HUMAN REVIEW"
        print(f"{text!r}")
        print(
            f"  -> {target}  (best guess: {result['label']}, "
            f"confidence {result['confidence']:.2f}, threshold {result['threshold']:.2f})"
        )
        features = ", ".join(
            f"{f['feature']} {f['weight']:+.2f}" for f in result["top_features"][:6]
        )
        print(f"  why: {features}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from message_router.experiments import evaluate_router
    from message_router.model import RouterModel

    model = RouterModel.load(args.model)
    metrics = evaluate_router(model, args.data_dir, args.reports_dir)
    if not args.no_figures:
        try:
            from message_router.plots import make_figures
        except ImportError:
            print("matplotlib is not installed; skipping figures (pip install -e '.[report]')")
        else:
            make_figures(args.reports_dir)
    fc, ab = metrics["forced_choice"], metrics["with_abstention"]
    print(f"test messages: {metrics['n_test']} in scope, {metrics['n_out_of_scope_test']} out")
    print(
        f"forced choice: accuracy {fc['accuracy']:.3f} "
        f"[{fc['accuracy_ci'][0]:.3f}, {fc['accuracy_ci'][1]:.3f}], "
        f"macro-F1 {fc['macro_f1']:.3f} [{fc['macro_f1_ci'][0]:.3f}, {fc['macro_f1_ci'][1]:.3f}]"
    )
    print(
        f"with abstention at {metrics['threshold']:.3f}: coverage {ab['in_scope_coverage']:.3f}, "
        f"accuracy on answered {ab['in_scope_selective_accuracy']:.3f}, "
        f"out-of-scope sent to human {ab['out_of_scope_rejection_rate']:.3f}"
    )
    print(f"reports written to {args.reports_dir}/")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from message_router.api import create_app

    uvicorn.run(create_app(args.model), host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point used by the ``message-router`` console script."""
    args = build_parser().parse_args(argv)
    handlers = {
        "ablation": _cmd_ablation,
        "train": _cmd_train,
        "predict": _cmd_predict,
        "evaluate": _cmd_evaluate,
        "serve": _cmd_serve,
    }
    try:
        return handlers[args.command](args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
