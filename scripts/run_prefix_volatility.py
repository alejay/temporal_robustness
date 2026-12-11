"""
Per-step prefix volatility from existing trained checkpoints.

Uses the same data loading, checkpoint loading and configuration defaults as
scripts/run_perturbation_test.py (non-fast mode). Writes to its own output
folder (results/prefix_volatility by default), refuses to overwrite it, and
checks that per-patient total variation reproduces the stored perturbation run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnostics.perturbation_test import parse_float_list, run_prefix_volatility
from diagnostics.prefix_volatility import (
    build_payload,
    check_against_reference,
    save_prefix_volatility_outputs,
    steps_frame,
)
from experiment_registry import DATASET_REGISTRY, TASK_REGISTRY
from run_perturbation_test import (
    DEFAULTS as PERTURBATION_DEFAULTS,
    get_device,
    load_model_checkpoint,
    parse_name_list,
)
from tracking import collect_git_metadata


DEFAULTS = dict(
    PERTURBATION_DEFAULTS,
    output_subdir="prefix_volatility",
    reference_json="perturbation_test/perturbation_test_results.json",
    overwrite=False,
)


def parse_args():
    """CLI for the per-step prefix-volatility run; other settings follow DEFAULTS."""
    parser = argparse.ArgumentParser(
        description="Per-step prefix volatility from existing checkpoints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw_dir", type=str, default=DEFAULTS["raw_dir"],
                        help="Directory containing raw dataset files.")
    parser.add_argument("--results_dir", type=str, default=DEFAULTS["results_dir"],
                        help="Base results directory containing checkpoints.")
    parser.add_argument("--run_subdir", type=str, default=DEFAULTS["run_subdir"],
                        help="Optional isolated run root under results_dir.")
    parser.add_argument("--models", type=str, default=DEFAULTS["models"],
                        help="Comma-separated learned models to evaluate.")
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"],
                        help="Prediction torch seed (latent ODE sampling).")
    parser.add_argument("--max_patients", type=int, default=DEFAULTS["max_patients"],
                        help="Optional cap on loaded patients (debug only; "
                             "the reproduction check will then fail).")
    parser.add_argument("--output_subdir", type=str, default=DEFAULTS["output_subdir"],
                        help="Output folder under the run root.")
    parser.add_argument("--reference_json", type=str, default=DEFAULTS["reference_json"],
                        help="Stored perturbation results (relative to run root) whose "
                             "prefix-volatility TV must be reproduced.")
    parser.add_argument("--overwrite", action="store_true", default=DEFAULTS["overwrite"],
                        help="Allow writing into a non-empty output folder.")
    args = parser.parse_args()

    cfg = argparse.Namespace(**DEFAULTS)
    for key, value in vars(args).items():
        setattr(cfg, key, value)
    cfg.fast = False
    cfg.retention_levels = parse_float_list(cfg.retention_levels)
    cfg.timestamp_factors = parse_float_list(cfg.timestamp_factors)
    return cfg


def main():
    """Score all prefixes, check against the stored run, and save outputs."""
    cfg = parse_args()
    run_root = Path(cfg.results_dir)
    if cfg.run_subdir:
        run_root = run_root / cfg.run_subdir
    out_dir = run_root / cfg.output_subdir
    if out_dir.exists() and any(out_dir.iterdir()) and not cfg.overwrite:
        sys.exit(f"Refusing to overwrite non-empty {out_dir}; pass --overwrite or "
                 "choose another --output_subdir.")

    selected_models = parse_name_list(cfg.models)
    device = get_device()

    print("\n── Loading data ────────────────────────────────────────────────")
    raw_splits, raw_regimes, meta = DATASET_REGISTRY[cfg.dataset].load(cfg)
    splits, regimes, meta = TASK_REGISTRY[cfg.task].apply(raw_splits, raw_regimes, meta, cfg)
    test_ds = regimes["dense"]["test"]
    print(f"  Dataset: {meta['dataset_name']} | Task: {meta['task_name']}")
    print(f"  Test patients: {len(test_ds)} | Features: {meta['n_features']}")

    print("\n── Loading checkpoints ─────────────────────────────────────────")
    methods = {}
    for model_name in selected_models:
        methods[model_name] = load_model_checkpoint(model_name, cfg, meta, device, run_root)
        print(f"  Loaded {model_name}")

    print("\n── Prefix volatility per step ──────────────────────────────────")
    steps_by_model = {}
    for model_name, method in methods.items():
        res = run_prefix_volatility(model_name, method, test_ds, device, cfg, keep_steps=True)
        steps_by_model[model_name] = res["steps"]
        print(f"  {model_name}: {res['n_patients']} patients, {len(res['steps'])} scored prefixes")
    df = steps_frame(steps_by_model)

    check = None
    ref_path = run_root / cfg.reference_json
    if ref_path.exists():
        check = check_against_reference(df, json.loads(ref_path.read_text()), cfg.reference_json)
        print(f"\nReproduction check vs {ref_path}: {'PASSED' if check['passed'] else 'FAILED'}")
        for row in check["rows"]:
            print(f"  {row['model']}: n {row['ref_n']} -> {row['new_n']}, "
                  f"mean TV {row['ref_mean_tv']} -> {row['new_mean_tv']}")
        if not check["passed"]:
            sys.exit("Per-step TV does not reproduce the stored prefix-volatility run; "
                     "no outputs written.")
    else:
        print(f"\nWarning: reference {ref_path} not found; reproduction check skipped.")

    git_meta = collect_git_metadata(ROOT)
    run_meta = {
        "dataset": meta["dataset_name"],
        "task": meta["task_name"],
        "regime": "dense",
        "split": "test",
        "n_test_patients": len(test_ds),
        "seed": cfg.seed,
        "device": str(device),
        "git_commit": git_meta.get("git_commit"),
        "git_dirty": git_meta.get("git_dirty"),
    }
    payload = build_payload(df, run_meta, check)
    save_prefix_volatility_outputs(df, payload, out_dir)
    print(f"\nOutputs saved to {out_dir}")
    for name in ("steps.csv", "summary.md", "delta_vs_prefix.png"):
        print(f"  {out_dir / name}")
    print("Done.")


if __name__ == "__main__":
    main()
