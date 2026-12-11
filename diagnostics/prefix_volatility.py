"""
Per-step prefix volatility.

Extends ``run_prefix_volatility`` (diagnostics/perturbation_test.py) from
per-patient totals to per-step changes. A step at prefix length L is
|p(L) - p(L-1)|, the change in predicted mortality when one more observation
time point is appended. Steps are summarised by prefix-length bin, by
elapsed-hours bin, and per patient (TV / n_steps) so that patients with long
records do not dominate.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnostics.perturbation_test import MODEL_LABELS, _fmt
from diagnostics.repeated_metrics import MODEL_COLORS, MODEL_MARKERS, MODEL_ORDER


# Inclusive integer ranges of prefix length (number of time points).
PREFIX_BINS: List[Tuple[str, int, float]] = [
    ("2–5", 2, 5),
    ("6–10", 6, 10),
    ("11–20", 11, 20),
    ("21–40", 21, 40),
    ("41+", 41, math.inf),
]
# Half-open [lo, hi) hour ranges; the last bin also includes its upper edge.
HOUR_BINS: List[Tuple[str, float, float]] = [
    ("0–6", 0.0, 6.0),
    ("6–12", 6.0, 12.0),
    ("12–24", 12.0, 24.0),
    ("24–36", 24.0, 36.0),
    ("36–48", 36.0, 48.0),
]
STEP_COLUMNS = ["model", "patient_id", "prefix_length", "elapsed_hours",
                "prob", "abs_delta", "label"]


def model_rank(model: str) -> int:
    """Position in MODEL_ORDER; unlisted models sort last."""
    return MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER)


def steps_frame(steps_by_model: Dict[str, List[dict]]) -> pd.DataFrame:
    """Stack per-model step rows into one frame in display order."""
    frames = []
    for model in sorted(steps_by_model, key=model_rank):
        df = pd.DataFrame(steps_by_model[model])
        df.insert(0, "model", model)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=STEP_COLUMNS)
    return out[STEP_COLUMNS]


def assign_prefix_bin(prefix_length: pd.Series) -> pd.Series:
    """Label each prefix length with its PREFIX_BINS label."""
    out = pd.Series(pd.NA, index=prefix_length.index, dtype="object")
    for label, lo, hi in PREFIX_BINS:
        out[(prefix_length >= lo) & (prefix_length <= hi)] = label
    return out


def assign_hour_bin(hours: pd.Series) -> pd.Series:
    """Label each elapsed time with its HOUR_BINS label; out-of-range stays NA."""
    out = pd.Series(pd.NA, index=hours.index, dtype="object")
    last = len(HOUR_BINS) - 1
    for i, (label, lo, hi) in enumerate(HOUR_BINS):
        upper = (hours <= hi) if i == last else (hours < hi)
        out[(hours >= lo) & upper] = label
    return out


def _dist(vals: np.ndarray) -> dict:
    """Mean, median and quartiles of a 1-D array (None when empty)."""
    if len(vals) == 0:
        return {"mean": None, "median": None, "q1": None, "q3": None}
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    return {"mean": float(vals.mean()), "median": float(med),
            "q1": float(q1), "q3": float(q3)}


def summarize_by_bin(df: pd.DataFrame, bin_col: str, bin_labels: List[str]) -> List[dict]:
    """
    Per model and bin: patient/step counts, step-level |Δp| distribution, and
    the patient-averaged mean (each patient's mean |Δp| in the bin, averaged).
    """
    steps = df[df["abs_delta"].notna() & df[bin_col].notna()]
    rows = []
    for model in sorted(df["model"].unique(), key=model_rank):
        sub_m = steps[steps["model"] == model]
        for label in bin_labels:
            sub = sub_m[sub_m[bin_col] == label]
            vals = sub["abs_delta"].to_numpy(dtype=float)
            per_patient = sub.groupby("patient_id")["abs_delta"].mean().to_numpy(dtype=float)
            rows.append({
                "model": model,
                "bin": label,
                "n_patients": int(sub["patient_id"].nunique()),
                "n_steps": int(len(vals)),
                **_dist(vals),
                "patient_mean": float(per_patient.mean()) if len(per_patient) else None,
            })
    return rows


def summarize_per_patient(df: pd.DataFrame) -> List[dict]:
    """
    Per model: distribution across patients of TV_i / n_steps_i (mean |Δp| per
    patient over consecutive single-point steps), next to the pooled step mean.
    """
    steps = df[df["abs_delta"].notna()]
    rows = []
    for model in sorted(df["model"].unique(), key=model_rank):
        sub = steps[steps["model"] == model]
        per = sub.groupby("patient_id")["abs_delta"].agg(["sum", "count"])
        norm = (per["sum"] / per["count"]).to_numpy(dtype=float)
        rows.append({
            "model": model,
            "n_patients": int(len(per)),
            "n_steps": int(per["count"].sum()),
            "median_steps_per_patient": float(per["count"].median()) if len(per) else None,
            "pooled_step_mean": float(sub["abs_delta"].mean()) if len(sub) else None,
            **{f"patient_{k}": v for k, v in _dist(norm).items()},
        })
    return rows


def _bin_table(title: str, unit: str, rows: List[dict]) -> List[str]:
    lines = [f"## {title}", ""]
    lines.append(f"| Model | {unit} | N patients | N steps | Mean \\|Δp\\| | Median | Q1 | Q3 "
                 "| Patient-averaged mean |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['bin']} | {r['n_patients']} | {r['n_steps']} | "
            f"{_fmt(r['mean'])} | {_fmt(r['median'])} | {_fmt(r['q1'])} | "
            f"{_fmt(r['q3'])} | {_fmt(r['patient_mean'])} |"
        )
    return lines + [""]


def format_prefix_volatility_summary(payload: dict) -> str:
    """Render the Markdown summary for per-step prefix volatility."""
    meta = payload["meta"]
    lines = ["# Prefix Volatility per Step", ""]
    lines.append(
        f"Held-out cohort: {meta['n_test_patients']} patients ({meta['dataset']} / "
        f"{meta['task']}, {meta['regime']} regime, {meta['split']} split). "
        f"Prediction torch seed: {meta['seed']}. Device: {meta['device']}. "
        f"Git commit: {meta.get('git_commit') or 'unknown'}"
        f"{' (dirty)' if meta.get('git_dirty') else ''}."
    )
    lines.append("")
    lines += [
        "**Definitions.** Every patient's record is cut into prefixes of length "
        "L = 2..T observation time points (as in the existing prefix-volatility test) "
        "and each prefix is scored. A step at L is |Δp| = |p(L) − p(L−1)|, so the "
        "first step of a patient is at L = 3 and the 2–5 bin holds L = 3, 4, 5. "
        "Elapsed hours is the time of the prefix's last time point (hours since "
        "ICU admission, 0.5 h resolution); hour bins are [lo, hi) with the last bin "
        "closed. A step is only formed between consecutive scored prefixes.",
        "",
        "Q1/Q3 are the 25th/75th percentiles of the step-level |Δp| in the bin. "
        "The patient-averaged mean first averages each patient's steps in the bin, "
        "then averages across patients. Long-L bins only contain patients with long "
        "records, so they are not the same patients as the short-L bins. Because "
        "|Δp| is right-skewed, the mean can lie above Q3.",
        "",
        "Landmarking predicts from the latest fitted landmark at or before the "
        "prefix's last time point, so it has no score before the first landmark, and "
        "its prediction only changes when a prefix crosses a landmark. Most of its "
        "steps are therefore exactly 0, and its median and IQR are 0.",
        "",
    ]

    check = payload.get("reproduction_check")
    if check:
        lines += ["## Reproduction check", ""]
        lines.append(
            f"Per-patient total variation recomputed from steps.csv vs "
            f"`{check['reference']}`: **{'PASSED' if check['passed'] else 'FAILED'}** "
            f"(tolerance {check['tol']})."
        )
        lines.append("")
        lines.append("| Model | N patients (ref) | N patients (new) | Mean TV (ref) | Mean TV (new) |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in check["rows"]:
            lines.append(
                f"| {r['model']} | {r['ref_n']} | {r['new_n']} | "
                f"{_fmt(r['ref_mean_tv'])} | {_fmt(r['new_mean_tv'])} |"
            )
        lines.append("")

    lines += _bin_table("Mean |Δp| by prefix length (time points)", "Prefix length",
                        payload["by_prefix_length"])
    lines += _bin_table("Mean |Δp| by elapsed hours", "Elapsed hours",
                        payload["by_elapsed_hours"])
    n_out = payload.get("n_steps_outside_hour_bins", {})
    if any(n_out.values()):
        lines.append("Steps outside the hour bins (excluded above): " +
                     ", ".join(f"{m}: {n}" for m, n in n_out.items()) + ".")
        lines.append("")

    lines += ["## Per-patient normalised |Δp| (TV / n_steps)", ""]
    lines.append(
        "Each patient contributes one value, TV_i / n_steps_i, regardless of record "
        "length. The pooled step mean weights every step equally, so long records count more."
    )
    lines.append("")
    lines.append("| Model | N patients | N steps | Median steps/patient | Pooled step mean "
                 "| Patient mean | Patient median | Patient Q1 | Patient Q3 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in payload["per_patient"]:
        lines.append(
            f"| {r['model']} | {r['n_patients']} | {r['n_steps']} | "
            f"{_fmt(r['median_steps_per_patient'], 1)} | {_fmt(r['pooled_step_mean'])} | "
            f"{_fmt(r['patient_mean'])} | {_fmt(r['patient_median'])} | "
            f"{_fmt(r['patient_q1'])} | {_fmt(r['patient_q3'])} |"
        )
    lines += ["", "Per-step data: `steps.csv` (one row per scored prefix; `abs_delta` "
              "is empty for a patient's first scored prefix). Figure: `delta_vs_prefix.png`.", ""]
    return "\n".join(lines)


def plot_delta_vs_prefix(rows: List[dict], out_path: Path) -> None:
    """Mean |Δp| per prefix-length bin, one line per model, IQR as a shaded band."""
    labels = [b[0] for b in PREFIX_BINS]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    models = sorted({r["model"] for r in rows}, key=model_rank)
    for model in models:
        by_bin = {r["bin"]: r for r in rows if r["model"] == model}
        mean = np.array([by_bin[l]["mean"] if by_bin.get(l) and by_bin[l]["mean"] is not None
                         else np.nan for l in labels], dtype=float)
        q1 = np.array([by_bin[l]["q1"] if by_bin.get(l) and by_bin[l]["q1"] is not None
                       else np.nan for l in labels], dtype=float)
        q3 = np.array([by_bin[l]["q3"] if by_bin.get(l) and by_bin[l]["q3"] is not None
                       else np.nan for l in labels], dtype=float)
        color = MODEL_COLORS.get(model)
        ax.fill_between(x, q1, q3, color=color, alpha=0.14, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2, marker=MODEL_MARKERS.get(model, "o"),
                markersize=6, markeredgecolor="white", markeredgewidth=1,
                label=MODEL_LABELS.get(model, model))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Prefix length (observation time points)")
    ax.set_ylabel("|Δp| per added time point")
    ax.set_title("Prediction change per step vs prefix length\n"
                 "line = mean, band = IQR of step-level |Δp|", fontsize=11)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def check_against_reference(df: pd.DataFrame, reference: dict, ref_name: str,
                            tol: float = 5e-5) -> dict:
    """Recompute per-patient TV from steps and compare with the stored single run."""
    rows = []
    passed = True
    steps = df[df["abs_delta"].notna()]
    for model in sorted(df["model"].unique(), key=model_rank):
        ref = reference.get(model, {}).get("prefix_volatility", {})
        ref_tv = ref.get("summary", {}).get("total_variation", {}).get("mean")
        tv = steps[steps["model"] == model].groupby("patient_id")["abs_delta"].sum()
        new_tv = float(tv.mean()) if len(tv) else None
        ok = (ref_tv is not None and new_tv is not None
              and abs(ref_tv - new_tv) <= tol and ref.get("n_patients") == len(tv))
        passed = passed and ok
        rows.append({"model": model, "ref_n": ref.get("n_patients"), "new_n": int(len(tv)),
                     "ref_mean_tv": ref_tv, "new_mean_tv": new_tv, "ok": bool(ok)})
    return {"reference": ref_name, "tol": tol, "passed": bool(passed), "rows": rows}


def build_payload(df: pd.DataFrame, meta: dict, check: Optional[dict]) -> dict:
    """Assemble all summaries from the per-step frame (adds bin columns in place)."""
    df["prefix_bin"] = assign_prefix_bin(df["prefix_length"])
    df["hour_bin"] = assign_hour_bin(df["elapsed_hours"])
    stepped = df[df["abs_delta"].notna()]
    return {
        "meta": meta,
        "reproduction_check": check,
        "by_prefix_length": summarize_by_bin(df, "prefix_bin", [b[0] for b in PREFIX_BINS]),
        "by_elapsed_hours": summarize_by_bin(df, "hour_bin", [b[0] for b in HOUR_BINS]),
        "n_steps_outside_hour_bins": {
            m: int(stepped[(stepped["model"] == m) & stepped["hour_bin"].isna()].shape[0])
            for m in sorted(df["model"].unique(), key=model_rank)
        },
        "per_patient": summarize_per_patient(df),
    }


def save_prefix_volatility_outputs(df: pd.DataFrame, payload: dict, out_dir: Path) -> None:
    """Write steps.csv, summary.md and delta_vs_prefix.png."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df[STEP_COLUMNS].to_csv(out_dir / "steps.csv", index=False, float_format="%.6g")
    (out_dir / "summary.md").write_text(format_prefix_volatility_summary(payload))
    plot_delta_vs_prefix(payload["by_prefix_length"], out_dir / "delta_vs_prefix.png")
