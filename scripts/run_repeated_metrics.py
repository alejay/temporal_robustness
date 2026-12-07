"""
Repeated-thinning AUC / calibration from existing trained checkpoints.

Uses the same data loading, checkpoint loading and configuration defaults as
scripts/run_perturbation_test.py (non-fast mode). Writes to a new output folder
and refuses to overwrite existing outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnostics.perturbation_test import parse_float_list
from diagnostics.repeated_metrics import (
    DEFAULT_RETENTION_LEVELS,
    check_against_single_run,
    ece_change_table,
    run_repeated_thinning_metrics,
    save_repeated_metrics_outputs,
)
from experiment_registry import DATASET_REGISTRY, TASK_REGISTRY
from run_perturbation_test import (
    DEFAULTS as PERTURBATION_DEFAULTS,
    _checkpoint_for,
    get_device,
    load_model_checkpoint,
    parse_name_list,
)
from tracking import collect_git_metadata


DEFAULTS = dict(
    PERTURBATION_DEFAULTS,
    retention_levels=",".join(str(r) for r in DEFAULT_RETENTION_LEVELS),
    n_repeats=10,
    output_subdir="repeated_metrics",
    reference_json="perturbation_test/perturbation_test_results.json",
    overwrite=False,
)


def parse_args():
    """CLI for the repeated-thinning metrics run; other settings follow DEFAULTS."""
    parser = argparse.ArgumentParser(
        description="Repeated-thinning AUC/calibration from existing checkpoints.",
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
                        help="Base seed; repeat r thins with seed + r.")
    parser.add_argument("--retention_levels", type=str, default=DEFAULTS["retention_levels"],
                        help="Comma-separated retention fractions (1.0 = no thinning).")
    parser.add_argument("--n_repeats", type=int, default=DEFAULTS["n_repeats"],
                        help="Thinning repeats per retention level < 1.0.")
    parser.add_argument("--output_subdir", type=str, default=DEFAULTS["output_subdir"],
                        help="Output folder under the run root.")
    parser.add_argument("--reference_json", type=str, default=DEFAULTS["reference_json"],
                        help="Single-run perturbation results (relative to run root) "
                             "that repeat 0 must reproduce.")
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
    """Run repeated-thinning metrics, check repeat 0, and save outputs."""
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

    print("\n── Repeated-thinning metrics ───────────────────────────────────")
    results = {}
    for model_name, method in methods.items():
        results[model_name] = run_repeated_thinning_metrics(
            model_name, method, test_ds, device, cfg)

    check = None
    ref_path = run_root / cfg.reference_json
    if ref_path.exists():
        check = check_against_single_run(results, json.loads(ref_path.read_text()))
        print(f"\nReproduction check vs {ref_path}: "
              f"{'PASSED' if check['passed'] else 'FAILED'} "
              f"(max |diff| = {check['max_abs_diff']})")
        if not check["passed"]:
            for row in check["rows"]:
                if not row["ok"]:
                    print(f"  {row['model']} r={row['retention']} {row['metric']}: "
                          f"reference={row['reference']} repeat0={row['repeat0']} "
                          f"diff={row['diff']}")
            sys.exit("Repeat 0 does not reproduce the single-run values; "
                     "no outputs written.")
    else:
        print(f"\nWarning: reference {ref_path} not found; reproduction check skipped.")

    git_meta = collect_git_metadata(ROOT)
    payload = {
        "meta": {
            "dataset": meta["dataset_name"],
            "task": meta["task_name"],
            "regime": "dense",
            "split": "test",
            "n_test_patients": len(test_ds),
            "seed": cfg.seed,
            "n_repeats": cfg.n_repeats,
            "retention_levels": cfg.retention_levels,
            "thinning_seeds": {
                str(r): ([cfg.seed + k for k in range(cfg.n_repeats)] if r < 1.0 else None)
                for r in cfg.retention_levels
            },
            "prediction_torch_seed": cfg.seed,
            "device": str(device),
            "ece_bins": 10,
            "config": vars(cfg),
            "checkpoints": {m: str(_checkpoint_for(m, run_root).resolve())
                            for m in selected_models},
            "git_commit": git_meta.get("git_commit"),
            "git_dirty": git_meta.get("git_dirty"),
            "reference_json": str(ref_path),
        },
        "reproduction_check": check,
        "ece_change": ece_change_table(results),
        "results": results,
    }
    save_repeated_metrics_outputs(payload, out_dir)
    print(f"\nOutputs saved to {out_dir}")
    print(f"  {out_dir / 'repeated_metrics_results.json'}")
    print(f"  {out_dir / 'summary.md'}")
    print(f"  {out_dir / 'auc_ece_vs_retention.png'}")
    print("Done.")


if __name__ == "__main__":
    main()
