"""
Publication-oriented figures from dogfight training artifacts.

Inputs (repo root by default):
  - train_episode_kpis.jsonl  (one JSON object per finished episode)
  - train_progress.json       (optional; latest dashboard snapshot)

Outputs under experiment_results/figures/:
  - paper_dogfight_win_rates.png — rolling defence (blue) win rate in % only
  - paper_dogfight_red_win_by_matchup.png — rolling red win % vs **training episode index** for R1×B1,
    R5×B1, R1×B5 (needs red_team_size / blue_team_size on KPI lines)
  - dogfight_episode_kpis.csv   — flat copy of KPI log for supplements

Attack/convoy-only diagnostics (intercept histogram, engagement curves) are not generated.

Run from repo root:
  python -m experiments.paper_dogfight_charts
  python -m experiments.paper_dogfight_charts --kpi-log /path/to/train_episode_kpis.jsonl

Requires: matplotlib
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiment_results"
FIGURES_DIR = RESULTS_DIR / "figures"


def _load_kpi_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _export_csv(rows: list[dict], dest: Path) -> None:
    if not rows:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    keys: set[str] = set()
    for r in rows:
        keys.update(r.keys())
    fieldnames = sorted(keys)
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _rolling_rate(flags: list[int], window: int) -> list[float]:
    out: list[float] = []
    for i in range(len(flags)):
        lo = max(0, i - window + 1)
        chunk = flags[lo : i + 1]
        out.append(sum(chunk) / max(1, len(chunk)))
    return out


def _rolling_red_win_rates(sub: list[dict], window: int) -> list[float]:
    """Rolling red win rate (0..1) for KPI rows in order; len == len(sub)."""
    if not sub:
        return []
    reds = [1 if str(r.get("winner") or "") == "red" else 0 for r in sub]
    w = max(1, min(int(window), len(sub)))
    return _rolling_rate(reds, w)


def _plot_red_win_by_matchup(rows: list[dict], window: int) -> None:
    """Rolling red win rate vs global episode index for fixed R×B matchups."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    # User-facing order: red 1 blue 1, red 5 blue 1, red 1 blue 5
    matchups: list[tuple[tuple[int, int], str]] = [
        ((1, 1), "R1 × B1"),
        ((5, 1), "R5 × B1"),
        ((1, 5), "R1 × B5"),
    ]
    colors = ("#8e44ad", "#c0392b", "#16a085")

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    any_line = False
    for idx, ((r_s, b_s), label) in enumerate(matchups):
        sub_meta = [
            (t, row)
            for t, row in enumerate(rows, start=1)
            if int(row.get("red_team_size") or -1) == r_s
            and int(row.get("blue_team_size") or -1) == b_s
        ]
        if len(sub_meta) < 2:
            continue
        xs = [t for t, _ in sub_meta]
        sub = [row for _, row in sub_meta]
        w_use = min(window, max(5, len(sub) // 5))
        if len(sub) < 5:
            w_use = max(1, min(3, len(sub)))
        roll = _rolling_red_win_rates(sub, w_use)
        y_pct = [100.0 * v for v in roll]
        color = colors[idx]
        ax.plot(
            xs,
            y_pct,
            "-",
            color=color,
            label=f"{label} (rolling {w_use} ep., n={len(sub)})",
            linewidth=1.4,
        )
        any_line = True

    if not any_line:
        plt.close(fig)
        print(
            "[paper_dogfight_charts] skip red-win-by-matchup: no episodes with "
            "red_team_size/blue_team_size for matchups R1×B1, R5×B1, R1×B5 (log needs those KPI fields)",
        )
        return

    ax.set_xlabel("Training episode index (order in train_episode_kpis.jsonl)")
    ax.set_ylabel("Red win rate (%)")
    ax.set_ylim(-2.0, 102.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Rolling red win rate by team matchup (from train_episode_kpis.jsonl)")
    fig.tight_layout()
    from experiments.savefig_atomic import savefig_atomic

    out = FIGURES_DIR / "paper_dogfight_red_win_by_matchup.png"
    savefig_atomic(fig, out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def generate_figures(
    kpi_path: Path | None = None,
    progress_path: Path | None = None,
    window: int = 100,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib required: pip install matplotlib")
        return

    kpi_path = kpi_path or (ROOT / "train_episode_kpis.jsonl")
    progress_path = progress_path or (ROOT / "train_progress.json")
    rows = _load_kpi_rows(kpi_path)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    csv_out = RESULTS_DIR / "dogfight_episode_kpis.csv"
    _export_csv(rows, csv_out)
    if csv_out.exists():
        print(f"Wrote {csv_out} ({len(rows)} episodes)")

    if len(rows) < 2:
        print(f"Skip figures: need KPI rows at {kpi_path} (got {len(rows)})")
        return

    n = list(range(1, len(rows) + 1))
    winners = [str(r.get("winner") or "") for r in rows]
    blue_f = [1 if w == "blue" else 0 for w in winners]

    w = min(window, max(5, len(rows) // 5))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    y_pct = [100.0 * v for v in _rolling_rate(blue_f, w)]
    ax.plot(n, y_pct, label=f"Defence win % (rolling {w} ep.)", color="#2980b9")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Defence win rate (%)")
    ax.set_ylim(-2.0, 102.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    ax.set_title("Rolling defence success (blue wins only, from train_episode_kpis.jsonl)")
    fig.tight_layout()
    from experiments.savefig_atomic import savefig_atomic

    savefig_atomic(fig, FIGURES_DIR / "paper_dogfight_win_rates.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIGURES_DIR / 'paper_dogfight_win_rates.png'}")

    _plot_red_win_by_matchup(rows, window)

    if progress_path.exists():
        try:
            snap = json.loads(progress_path.read_text())
        except (OSError, json.JSONDecodeError):
            snap = {}
        summary_path = RESULTS_DIR / "paper_training_snapshot.json"
        summary_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        print(f"Wrote {summary_path}")

    try:
        from experiments.run_team_size_sweep import plot_team_size_sweep_from_csv

        plot_team_size_sweep_from_csv()
    except Exception as exc:
        print(f"[paper_dogfight_charts] team-size figure: {exc}")


def main():
    p = argparse.ArgumentParser(description="Build paper figures from dogfight KPI log")
    p.add_argument("--kpi-log", type=Path, default=None)
    p.add_argument("--progress", type=Path, default=None)
    p.add_argument("--window", type=int, default=100)
    args = p.parse_args()
    generate_figures(kpi_path=args.kpi_log, progress_path=args.progress, window=args.window)


if __name__ == "__main__":
    main()
