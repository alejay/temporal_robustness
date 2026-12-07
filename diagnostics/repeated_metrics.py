"""
Repeated-thinning predictive metrics.

Extends the single-seed sparsity response with a spread across repeated random
thinnings. Thinning seeds are ``cfg.seed + repeat``, the same seeds used by
``run_repeated_thinning_instability``, so repeat 0 reproduces the single run in
``run_sparsity_response``. Existing perturbation functions are reused unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnostics.perturbation_test import (
    MODEL_LABELS,
    _dataset,
    _fmt,
    predict_patient_probs,
    predictive_metrics,
    thin_records,
)


DEFAULT_RETENTION_LEVELS = [1.0, 0.75, 0.5, 0.25, 0.1]
SUMMARY_METRICS = ["auc", "brier", "log_loss", "ece", "ece_incl_p1",
                   "mean_pred", "observed_rate"]

# Categorical slots 1-5 of the dataviz reference palette (validated, light mode),
# assigned in fixed model order so colour follows the model.
MODEL_COLORS = {
    "grud": "#257de0",
    "latent_ode": "#f47230",
    "transformer": "#00b894",
    "state_space": "#f2a600",
    "landmarking": "#ee7fac",
}
MODEL_MARKERS = {
    "grud": "o",
    "latent_ode": "s",
    "transformer": "^",
    "state_space": "D",
    "landmarking": "v",
}

# Display order for tables and figures: from no carried-forward state
# (landmarking) to explicit probabilistic state propagation (state-space).
# Models not listed keep their run order after these.
MODEL_ORDER = ["landmarking", "transformer", "grud", "latent_ode", "state_space"]


def _ordered(mapping: dict) -> list:
    """Items of a model-keyed dict in MODEL_ORDER, unlisted models last."""
    rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    return sorted(mapping.items(), key=lambda kv: rank.get(kv[0], len(rank)))


def _ece_inclusive(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width ECE identical to ``_ece`` except the last bin includes p == 1.0."""
    if len(probs) == 0:
        return float("nan")
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if i == n_bins - 1:
            idx = (probs >= lo) & (probs <= hi)
        else:
            idx = (probs >= lo) & (probs < hi)
        if idx.sum() == 0:
            continue
        total += (idx.sum() / len(probs)) * abs(labels[idx].mean() - probs[idx].mean())
    return float(total)


def repeat_metrics(pred_map: Dict[str, dict]) -> dict:
    """Existing predictive metrics plus inclusive ECE and mean predicted vs observed."""
    out = predictive_metrics(pred_map)
    probs = np.array([v["prob"] for v in pred_map.values()], dtype=float)
    labels = np.array([v["label"] for v in pred_map.values()], dtype=float)
    out["ece_incl_p1"] = _ece_inclusive(probs, labels)
    out["n_prob_eq_1"] = int(np.sum(probs >= 1.0))
    out["mean_pred"] = float(probs.mean()) if len(probs) else None
    out["observed_rate"] = float(labels.mean()) if len(labels) else None
    return out


def run_repeated_thinning_metrics(method_name, method, dataset, device, cfg,
                                  retention_levels: Optional[List[float]] = None) -> dict:
    """
    Predictive metrics for each of ``cfg.n_repeats`` thinnings per retention level.

    Retention >= 1.0 involves no thinning and is computed once. Prediction uses
    the same torch seed (``cfg.seed``) as the existing perturbation tests.
    """
    levels = retention_levels if retention_levels is not None else cfg.retention_levels
    by_retention = {}
    for retention in levels:
        n_rep = 1 if retention >= 1.0 else int(cfg.n_repeats)
        repeats = []
        for repeat in range(n_rep):
            seed = int(cfg.seed + repeat)
            recs = thin_records(dataset.records, retention, seed)
            preds = predict_patient_probs(
                method_name, method, _dataset(recs, dataset), device,
                cfg.batch_size, cfg.n_ode_samples, cfg.seed,
            )
            item = repeat_metrics(preds)
            item["repeat"] = repeat
            item["thinning_seed"] = seed if retention < 1.0 else None
            repeats.append(item)
            print(f"  {method_name} retention={retention} repeat={repeat} "
                  f"AUC={_fmt(item['auc'])} ECE={_fmt(item['ece'])}")
        by_retention[str(retention)] = {
            "n_repeats": n_rep,
            "repeats": repeats,
            "summary": summarize_repeats(repeats),
        }
    return {"by_retention": by_retention}


def summarize_repeats(repeats: List[dict]) -> dict:
    """Mean, SD (ddof=1), min and max of each metric across repeats."""
    out = {}
    for key in SUMMARY_METRICS:
        vals = np.array([r[key] for r in repeats if r.get(key) is not None], dtype=float)
        if len(vals) == 0:
            out[key] = {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
            continue
        out[key] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "n": int(len(vals)),
        }
    return out


def check_against_single_run(results: dict, reference: dict, tol: float = 5e-5) -> dict:
    """
    Compare repeat 0 with the single-seed sparsity response in an existing
    ``perturbation_test_results.json``. ``tol`` is half a unit in the 4th
    decimal, i.e. agreement to the precision shown in summary.md.
    """
    rows = []
    for model, res in results.items():
        ref_by = reference.get(model, {}).get("sparsity_response", {}).get("by_retention", {})
        for retention, item in res["by_retention"].items():
            ref = ref_by.get(retention)
            rep0 = item["repeats"][0]
            for metric in ("auc", "ece"):
                ref_val = None if ref is None else ref.get(metric)
                new_val = rep0.get(metric)
                diff = (None if ref_val is None or new_val is None
                        else float(new_val - ref_val))
                rows.append({
                    "model": model, "retention": retention, "metric": metric,
                    "reference": ref_val, "repeat0": new_val, "diff": diff,
                    "ok": diff is not None and abs(diff) <= tol,
                })
    diffs = [abs(r["diff"]) for r in rows if r["diff"] is not None]
    return {
        "tolerance": tol,
        "passed": bool(rows) and all(r["ok"] for r in rows),
        "max_abs_diff": max(diffs) if diffs else None,
        "rows": rows,
    }


def _range(s: dict) -> str:
    """Format a min–max pair."""
    return f"{_fmt(s['min'])}–{_fmt(s['max'])}"


def format_repeated_metrics_summary(payload: dict) -> str:
    """Render the Markdown summary for repeated-thinning metrics."""
    results = payload["results"]
    meta = payload["meta"]
    lines = ["# Repeated-Thinning Predictive Metrics", ""]
    lines.append(
        f"Held-out cohort: {meta['n_test_patients']} patients "
        f"({meta['dataset']} / {meta['task']}, dense regime, test split). "
        f"Thinning seeds: {meta['seed']} + repeat, repeats 0–{meta['n_repeats'] - 1} "
        f"(retention 1.0 has no thinning and is computed once). "
        f"Prediction torch seed: {meta['seed']}. "
        "ECE uses 10 equal-width bins; SD uses ddof=1 across repeats."
    )
    lines.append("")

    lines += ["## AUC and ECE across repeats", ""]
    lines.append("| Model | Retention | Repeats | AUC mean | AUC SD | AUC min | AUC max | "
                 "ECE mean | ECE SD | ECE min | ECE max |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model, res in _ordered(results):
        for retention, item in res["by_retention"].items():
            a, e = item["summary"]["auc"], item["summary"]["ece"]
            lines.append(
                f"| {model} | {retention} | {item['n_repeats']} | {_fmt(a['mean'])} | "
                f"{_fmt(a['sd'])} | {_fmt(a['min'])} | {_fmt(a['max'])} | "
                f"{_fmt(e['mean'])} | {_fmt(e['sd'])} | {_fmt(e['min'])} | {_fmt(e['max'])} |"
            )

    lines += ["", "## Mean predicted vs observed mortality", ""]
    lines.append("| Model | Retention | Mean predicted (mean) | Mean predicted (min–max) | "
                 "Observed mortality |")
    lines.append("|---|---:|---:|---:|---:|")
    for model, res in _ordered(results):
        for retention, item in res["by_retention"].items():
            p, o = item["summary"]["mean_pred"], item["summary"]["observed_rate"]
            lines.append(f"| {model} | {retention} | {_fmt(p['mean'])} | {_range(p)} | "
                         f"{_fmt(o['mean'])} |")

    lines += ["", "## ECE check: last bin including p = 1.0", ""]
    lines.append("The original ECE uses `[lo, hi)` for every bin, so predictions equal to "
                 "1.0 are dropped from the numerator but still count in the denominator. "
                 "The variant closes the last bin as `[0.9, 1.0]`. Reported as a check "
                 "only; the original ECE is the reported metric.")
    lines.append("")
    lines.append("| Model | Retention | ECE mean | ECE incl. p=1 mean | Max abs diff | "
                 "Max n(p = 1.0) per repeat |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for model, res in _ordered(results):
        for retention, item in res["by_retention"].items():
            reps = item["repeats"]
            dmax = max(abs(r["ece_incl_p1"] - r["ece"]) for r in reps)
            n1 = max(r["n_prob_eq_1"] for r in reps)
            lines.append(
                f"| {model} | {retention} | {_fmt(item['summary']['ece']['mean'])} | "
                f"{_fmt(item['summary']['ece_incl_p1']['mean'])} | {_fmt(dmax)} | {n1} |"
            )

    lines += ["", "## ECE change at 10% kept vs spread across repeats", ""]
    lines.append("Increase = mean ECE at the lowest retention − ECE at retention 1.0. "
                 "Spread = max − min across repeats at the lowest retention. "
                 "\"All repeats above\" means the minimum repeat ECE exceeds the unthinned ECE.")
    lines.append("")
    lines.append("| Model | ECE at 1.0 | ECE mean at low | Increase | Spread (min–max) | "
                 "SD | Increase / SD | All repeats above |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for model, row in _ordered(payload.get("ece_change", {})):
        lines.append(
            f"| {model} | {_fmt(row['ece_full'])} | {_fmt(row['ece_low_mean'])} | "
            f"{_fmt(row['increase'])} | {_fmt(row['spread'])} "
            f"({_fmt(row['ece_low_min'])}–{_fmt(row['ece_low_max'])}) | "
            f"{_fmt(row['ece_low_sd'])} | {_fmt(row['increase_over_sd'], 1)} | "
            f"{'yes' if row['all_repeats_above'] else 'no'} |"
        )

    check = payload.get("reproduction_check")
    if check:
        lines += ["", "## Reproduction check (repeat 0 vs results/perturbation_test)", ""]
        lines.append(
            f"Passed: {'yes' if check['passed'] else 'NO'} "
            f"(max |diff| = {check['max_abs_diff']:.2e}, tolerance {check['tolerance']:.0e}, "
            f"{len(check['rows'])} AUC/ECE values compared)."
        )
    lines.append("")
    return "\n".join(lines)


def ece_change_table(results: dict) -> dict:
    """ECE increase from full retention to the lowest retention vs repeat spread."""
    out = {}
    for model, res in results.items():
        by = res["by_retention"]
        keys = sorted(by, key=float)
        full_key, low_key = keys[-1], keys[0]
        if float(full_key) < 1.0 or full_key == low_key:
            continue
        full = by[full_key]["summary"]["ece"]["mean"]
        low = by[low_key]["summary"]["ece"]
        spread = low["max"] - low["min"]
        increase = low["mean"] - full
        out[model] = {
            "full_retention": full_key,
            "low_retention": low_key,
            "ece_full": full,
            "ece_low_mean": low["mean"],
            "ece_low_min": low["min"],
            "ece_low_max": low["max"],
            "ece_low_sd": low["sd"],
            "increase": increase,
            "spread": spread,
            "increase_over_sd": (increase / low["sd"]) if low["sd"] else None,
            "increase_exceeds_spread": bool(increase > spread),
            "all_repeats_above": bool(low["min"] > full),
        }
    return out


def plot_auc_ece_vs_retention(results: dict, out_path: Path) -> None:
    """Two panels (AUC, ECE) vs % observations kept; mean line, min–max error bars."""
    all_levels = sorted({float(k) for res in results.values() for k in res["by_retention"]},
                        reverse=True)
    pos = {lvl: i for i, lvl in enumerate(all_levels)}
    models = [m for m, _ in _ordered(results)]
    offsets = np.linspace(-0.12, 0.12, len(models)) if len(models) > 1 else [0.0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, metric, ylabel in [
        (axes[0], "auc", "AUC"),
        (axes[1], "ece", "ECE (10 equal-width bins)"),
    ]:
        for off, model in zip(offsets, models):
            xs, mean, lo, hi = [], [], [], []
            for key, item in results[model]["by_retention"].items():
                s = item["summary"][metric]
                if s["mean"] is None:
                    continue
                xs.append(pos[float(key)] + off)
                mean.append(s["mean"])
                lo.append(s["mean"] - s["min"])
                hi.append(s["max"] - s["mean"])
            order = np.argsort(xs)
            xs, mean = np.array(xs)[order], np.array(mean)[order]
            yerr = np.vstack([np.array(lo)[order], np.array(hi)[order]])
            color = MODEL_COLORS.get(model)
            ax.errorbar(
                xs, mean, yerr=yerr, color=color, marker=MODEL_MARKERS.get(model, "o"),
                markersize=6, linewidth=2, elinewidth=1.5, capsize=3,
                markeredgecolor="white", markeredgewidth=1,
                label=MODEL_LABELS.get(model, model),
            )
        ax.set_xticks(range(len(all_levels)))
        ax.set_xticklabels([f"{lvl * 100:.0f}%" for lvl in all_levels])
        ax.set_xlabel("Observations kept")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split(" ")[0], loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#999999")
        ax.tick_params(colors="#444444")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    n_rep = max(item["n_repeats"] for res in results.values()
                for item in res["by_retention"].values())
    fig.suptitle(f"Discrimination and calibration under thinning "
                 f"(mean, error bars = min–max over {n_rep} thinnings; 100% unthinned)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_repeated_metrics_outputs(payload: dict, out_dir: Path) -> None:
    """Write JSON, Markdown summary and the AUC/ECE figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "repeated_metrics_results.json").write_text(
        json.dumps(payload, indent=2, default=str))
    (out_dir / "summary.md").write_text(format_repeated_metrics_summary(payload))
    plot_auc_ece_vs_retention(payload["results"], out_dir / "auc_ece_vs_retention.png")
