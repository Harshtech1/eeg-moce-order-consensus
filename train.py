"""Train the paper baseline or one of the same-input 5 fps fusion models."""
import argparse
import contextlib
import fcntl
import json
from importlib.metadata import version
from pathlib import Path
import sys
import tempfile
import traceback

from training.host import checkout, PIN


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=("corrected_b0", "baseline_5fps", "order_consensus", "matched_mass"),
        required=True,
    )
    p.add_argument("--data", type=Path, required=True, help="Root of trusted, prepared EAV inputs")
    p.add_argument("--fold", choices=["all", *map(str, range(10))], default="0")
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--check-only", action="store_true", help="Validate 4,200 inputs on CPU and exit"
    )
    args = p.parse_args()
    if not __debug__:
        p.error("Use normal Python; the fold driver uses assertions for scientific checks.")
    args.upstream, args.upstream_commit = checkout(), PIN
    from training.inputs import verify_inputs, sha
    from training.fold import run
    import torch

    if not args.check_only and (
        torch.device(args.device).type != "cuda" or not torch.cuda.is_available()
    ):
        p.error("CUDA training requires a CUDA-enabled PyTorch build and a visible GPU.")
    print("Checking all 4,200 inputs…", flush=True)
    digest = verify_inputs(args)
    print(f"Validated inputs: {digest}", flush=True)
    if args.check_only:
        return
    root = Path(__file__).resolve().parent
    args.epochs, args.batch_size = 100, 50
    run_dir = args.output / args.model / "seed42"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = dict(
        model=args.model,
        upstream=PIN,
        seed=42,
        epoch_cap=100,
        batch_size=50,
        input_sha256=digest,
        gpu=torch.cuda.get_device_name(args.device),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=sys.version.split()[0],
        packages={k: version(k) for k in ("numpy", "pandas", "scipy", "scikit-learn", "geoopt")},
        source_sha256={
            k: sha(root / k)
            for k in (
                "train.py",
                "training/fold.py",
                "training/inputs.py",
                "novelty/order_consensus_attention.py",
            )
        },
    )
    with (run_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = run_dir / "config.json"
        if meta.exists() and config != json.loads(meta.read_text()):
            p.error("Run settings or inputs changed. Select a fresh --output directory.")
        write_json(meta, config)
        folds = range(10) if args.fold == "all" else [int(args.fold)]
        for args.fold in folds:
            folder = run_dir / f"fold_{args.fold:02}"
            files = ["predictions.csv", "best_state.pt", "summary.json"]
            if folder.exists():
                if json.loads((folder / "complete.json").read_text()) != {
                    k: sha(folder / k) for k in files
                }:
                    raise ValueError(f"Receipt mismatch: {folder}")
                print(f"Verified {folder}", flush=True)
                continue
            args.output_dir = Path(tempfile.mkdtemp(prefix=f".fold_{args.fold:02}-", dir=run_dir))
            print(f"Training fold {args.fold}. Log: {args.output_dir/'run.log'}", flush=True)
            with (args.output_dir / "run.log").open("x", buffering=1) as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    try:
                        summary = run(args)
                    except BaseException:
                        traceback.print_exc()
                        raise
            write_json(args.output_dir / "summary.json", summary)
            write_json(
                args.output_dir / "complete.json", {k: sha(args.output_dir / k) for k in files}
            )
            args.output_dir.rename(folder)
            print(f"Completed {folder}", flush=True)


if __name__ == "__main__":
    main()
