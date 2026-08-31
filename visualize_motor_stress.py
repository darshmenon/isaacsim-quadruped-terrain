#!/usr/bin/env python3
"""Visualize motor stress + foot contact forces from impedance analysis CSV.

Reads logs/impedance_analysis/steps.csv (from analyze_impedance.py) and writes:
  Motor
  - stress_timeseries_<lane>.png  — |tau|, peak |tau|, foot |F|, kp over time
  - stress_bars.png               — per-lane peak motor / contact stress
  - stress_scatter.png            — contact force vs motor torque (load coupling)
  - hot_joints.png                — which joint sees peak |tau| most often

  Force
  - force_per_foot_<lane>.png     — |F| per foot over time (variable vs fixed)
  - force_share_<lane>.png        — stacked load share across LF/RF/LH/RH
  - force_bars.png                — mean/peak |F| per foot × lane
  - force_vertical_<lane>.png     — Fz per foot (if xyz columns present)

No Isaac Sim required — pure matplotlib offline pass.

Usage
-----
    python visualize_motor_stress.py --csv logs/impedance_analysis/steps.csv
    python analyze_impedance.py --model models/best_model.zip --headless --plot
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FEET = ("LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT")
FOOT_XYZ = {
    "LF_FOOT": ("LF_Fx", "LF_Fy", "LF_Fz"),
    "RF_FOOT": ("RF_Fx", "RF_Fy", "RF_Fz"),
    "LH_FOOT": ("LH_Fx", "LH_Fy", "LH_Fz"),
    "RH_FOOT": ("RH_Fx", "RH_Fy", "RH_Fz"),
}
FOOT_COLORS = {
    "LF_FOOT": "#2ca02c",
    "RF_FOOT": "#ff7f0e",
    "LH_FOOT": "#9467bd",
    "RH_FOOT": "#8c564b",
}


def _load(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {
        "mode",
        "lane",
        "step",
        "tau_est_abs_mean",
        "foot_force_mean",
        "kp_mean",
    }
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"CSV missing columns: {sorted(missing)}")
    if "tau_est_abs_max" not in df.columns:
        df["tau_est_abs_max"] = df["tau_est_abs_mean"]
    if "foot_force_max" not in df.columns:
        df["foot_force_max"] = df["foot_force_mean"]
    if "tau_hot_joint" not in df.columns:
        df["tau_hot_joint"] = -1
    for foot in FEET:
        if foot not in df.columns:
            df[foot] = df["foot_force_mean"] / 4.0
    tau_n = df["tau_est_abs_max"] / max(df["tau_est_abs_max"].max(), 1e-6)
    f_n = df["foot_force_max"] / max(df["foot_force_max"].max(), 1e-6)
    df["stress_index"] = 0.6 * tau_n + 0.4 * f_n
    return df


def _has_xyz(df: pd.DataFrame) -> bool:
    return all(col in df.columns for cols in FOOT_XYZ.values() for col in cols)


def _timeseries(df: pd.DataFrame, out_dir: Path):
    for lane in df["lane"].unique():
        sub = df[df["lane"] == lane]
        fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
        fig.suptitle(f"Motor / contact stress — lane={lane}", fontsize=13)

        for mode, color in (("variable", "#1f77b4"), ("fixed", "#d62728")):
            m = sub[sub["mode"] == mode]
            if m.empty:
                continue
            x = np.arange(len(m))
            axes[0].plot(x, m["tau_est_abs_mean"], color=color, label=f"{mode} mean|τ|", lw=1.2)
            axes[0].plot(
                x, m["tau_est_abs_max"], color=color, ls="--", alpha=0.7, label=f"{mode} peak|τ|"
            )
            axes[1].plot(x, m["foot_force_mean"], color=color, label=f"{mode} mean|F|", lw=1.2)
            axes[1].plot(
                x, m["foot_force_max"], color=color, ls="--", alpha=0.7, label=f"{mode} peak|F|"
            )
            axes[2].plot(x, m["kp_mean"], color=color, label=mode, lw=1.2)
            axes[3].plot(x, m["stress_index"], color=color, label=mode, lw=1.2)

        axes[0].set_ylabel("motor |τ| (Nm)")
        axes[1].set_ylabel("foot |F| (N)")
        axes[2].set_ylabel("kp mean")
        axes[3].set_ylabel("stress index")
        axes[3].set_xlabel("step (concat episodes)")
        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)

        fig.tight_layout()
        fig.savefig(out_dir / f"stress_timeseries_{lane}.png", dpi=140)
        plt.close(fig)


def _force_per_foot(df: pd.DataFrame, out_dir: Path):
    for lane in df["lane"].unique():
        sub = df[df["lane"] == lane]
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
        fig.suptitle(f"Per-foot contact |F| — lane={lane}", fontsize=13)

        for ax, mode in zip(axes, ("variable", "fixed")):
            m = sub[sub["mode"] == mode]
            ax.set_title(mode)
            if m.empty:
                ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)
                continue
            x = np.arange(len(m))
            for foot in FEET:
                ax.plot(
                    x,
                    m[foot],
                    color=FOOT_COLORS[foot],
                    label=foot.replace("_FOOT", ""),
                    lw=1.1,
                )
            ax.set_ylabel("|F| (N)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8, ncol=4)

        axes[-1].set_xlabel("step (concat episodes)")
        fig.tight_layout()
        fig.savefig(out_dir / f"force_per_foot_{lane}.png", dpi=140)
        plt.close(fig)


def _force_share(df: pd.DataFrame, out_dir: Path):
    for lane in df["lane"].unique():
        for mode in ("variable", "fixed"):
            m = df[(df["lane"] == lane) & (df["mode"] == mode)]
            if m.empty:
                continue
            mats = np.column_stack([m[f].to_numpy(dtype=float) for f in FEET])
            total = np.clip(mats.sum(axis=1, keepdims=True), 1e-6, None)
            share = mats / total
            x = np.arange(len(m))

            fig, ax = plt.subplots(figsize=(11, 4))
            ax.stackplot(
                x,
                share.T,
                labels=[f.replace("_FOOT", "") for f in FEET],
                colors=[FOOT_COLORS[f] for f in FEET],
                alpha=0.85,
            )
            ax.set_ylim(0, 1)
            ax.set_ylabel("load share")
            ax.set_xlabel("step")
            ax.set_title(f"Foot load share — lane={lane} ({mode})")
            ax.legend(loc="upper right", ncol=4, fontsize=8)
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / f"force_share_{lane}.png", dpi=140)
            plt.close(fig)
            break


def _force_bars(df: pd.DataFrame, out_dir: Path):
    lanes = list(df["lane"].unique())
    modes = [m for m in ("variable", "fixed") if m in set(df["mode"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Contact force by foot × lane", fontsize=13)

    x = np.arange(len(lanes) * len(FEET))
    width = 0.35
    labels = []
    for lane in lanes:
        for foot in FEET:
            labels.append(f"{lane[:4]}-{foot[:2]}")

    for ax, agg, title in (
        (axes[0], "mean", "mean |F| (N)"),
        (axes[1], "max", "peak |F| (N)"),
    ):
        for i, mode in enumerate(modes):
            vals = []
            for lane in lanes:
                chunk = df[(df["lane"] == lane) & (df["mode"] == mode)]
                for foot in FEET:
                    if chunk.empty:
                        vals.append(0.0)
                    elif agg == "mean":
                        vals.append(float(chunk[foot].mean()))
                    else:
                        vals.append(float(chunk[foot].max()))
            ax.bar(x + (i - 0.5) * width, vals, width, label=mode)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel(title)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "force_bars.png", dpi=140)
    plt.close(fig)


def _force_vertical(df: pd.DataFrame, out_dir: Path):
    if not _has_xyz(df):
        return
    for lane in df["lane"].unique():
        sub = df[df["lane"] == lane]
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
        fig.suptitle(f"Vertical contact force Fz — lane={lane}", fontsize=13)
        for ax, mode in zip(axes, ("variable", "fixed")):
            m = sub[sub["mode"] == mode]
            ax.set_title(mode)
            if m.empty:
                continue
            x = np.arange(len(m))
            for foot, (_fx, _fy, fz) in FOOT_XYZ.items():
                ax.plot(
                    x,
                    m[fz],
                    color=FOOT_COLORS[foot],
                    label=foot.replace("_FOOT", ""),
                    lw=1.1,
                )
            ax.axhline(0.0, color="k", lw=0.6, alpha=0.5)
            ax.set_ylabel("Fz (N)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8, ncol=4)
        axes[-1].set_xlabel("step (concat episodes)")
        fig.tight_layout()
        fig.savefig(out_dir / f"force_vertical_{lane}.png", dpi=140)
        plt.close(fig)


def _bars(df: pd.DataFrame, out_dir: Path):
    lanes = list(df["lane"].unique())
    modes = [m for m in ("variable", "fixed") if m in set(df["mode"])]
    x = np.arange(len(lanes))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Peak motor / contact stress by lane", fontsize=13)

    metrics = [
        ("tau_est_abs_max", "peak |τ| (Nm)", axes[0]),
        ("foot_force_max", "peak |F| (N)", axes[1]),
        ("stress_index", "peak stress index", axes[2]),
    ]
    for metric, ylabel, ax in metrics:
        for i, mode in enumerate(modes):
            vals = []
            for lane in lanes:
                chunk = df[(df["lane"] == lane) & (df["mode"] == mode)]
                vals.append(float(chunk[metric].max()) if len(chunk) else 0.0)
            ax.bar(x + (i - 0.5) * width, vals, width, label=mode)
        ax.set_xticks(x)
        ax.set_xticklabels(lanes, rotation=30, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "stress_bars.png", dpi=140)
    plt.close(fig)


def _scatter(df: pd.DataFrame, out_dir: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for mode, color in (("variable", "#1f77b4"), ("fixed", "#d62728")):
        m = df[df["mode"] == mode]
        if m.empty:
            continue
        ax.scatter(
            m["foot_force_mean"],
            m["tau_est_abs_mean"],
            s=8,
            alpha=0.35,
            c=color,
            label=mode,
        )
    ax.set_xlabel("mean foot |F| (N)")
    ax.set_ylabel("mean motor |τ| (Nm)")
    ax.set_title("Contact load vs motor torque")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "stress_scatter.png", dpi=140)
    plt.close(fig)


def _hot_joints(df: pd.DataFrame, out_dir: Path):
    if (df["tau_hot_joint"] < 0).all():
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for mode, color in (("variable", "#1f77b4"), ("fixed", "#d62728")):
        m = df[df["mode"] == mode]
        if m.empty:
            continue
        counts = m["tau_hot_joint"].value_counts().sort_index()
        ax.plot(counts.index, counts.values, marker="o", color=color, label=mode)
    ax.set_xlabel("joint index (hottest |τ|)")
    ax.set_ylabel("steps as hottest joint")
    ax.set_title("Motor stress hotspot (joint with peak |τ|)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "hot_joints.png", dpi=140)
    plt.close(fig)


def render_report(csv_path: str, out_dir: str | None = None) -> Path:
    csv_path = str(csv_path)
    out = Path(out_dir) if out_dir else Path(csv_path).parent
    out.mkdir(parents=True, exist_ok=True)
    df = _load(csv_path)
    _timeseries(df, out)
    _bars(df, out)
    _scatter(df, out)
    _hot_joints(df, out)
    _force_per_foot(df, out)
    _force_share(df, out)
    _force_bars(df, out)
    _force_vertical(df, out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="logs/impedance_analysis/steps.csv")
    parser.add_argument("--out", default=None, help="Output dir (default: CSV folder)")
    args = parser.parse_args()
    if not os.path.isfile(args.csv):
        raise SystemExit(
            f"No CSV at {args.csv}. Run:\n"
            "  python analyze_impedance.py --model models/best_model.zip --headless --plot"
        )
    out = render_report(args.csv, args.out)
    print(f"Wrote motor + force figures to {out}/")
    for name in sorted(out.glob("*.png")):
        print(f"  {name.name}")


if __name__ == "__main__":
    main()
