"""
Inference-only rollouts (same sweep as best_weights_kill_time_plot): **defender win time** and
**defender win rate** vs **defender team size (N)** for fixed **attacker** counts per panel (default **1** and **5**),
using the same naming style as ``paper_team_size_win_rates.png``.

**Paper naming:** *defenders* = trained side (*red* in env); *attackers* = opposing force (*blue* in env).

The x-axis **N** sweeps **defender roster size** (``red_team_size``). **Attacker** count is **fixed** per
subplot (``blue_team_size`` from ``--attackers``). More defenders often helps win rate; more attackers
per panel (different subplot) shifts difficulty.

**Other outcomes** (attackers prevail, draw, etc.):

- ``conditional`` (**default**): mean win time averages **only** defender-win episodes.
- ``censor``: every episode contributes; non-wins use ``max_steps`` as a censored end time.

Outputs:
  experiment_results/best_weights_time_to_elim_eval.jsonl
  experiment_results/figures/paper_attacker_time_to_full_elim_best_weights.png

Run from repo root:
  python3 -m experiments.best_weights_time_to_elim_plot
  python3 -m experiments.best_weights_time_to_elim_plot --lost-handling censor --seed 1
  python3 -m experiments.best_weights_time_to_elim_plot --top-up --seed 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.best_weights_kill_time_plot import (
    DEFAULT_ATTACKER_COUNTS,
    FIGURES_DIR,
    RESULTS_DIR,
    _clamp_def_range,
    _load_kpi_rows,
    run_best_weights_kill_eval,
    warn_missing_best_weights_grid_cells,
)
from experiments.savefig_atomic import savefig_atomic

DEFAULT_LOG = RESULTS_DIR / "best_weights_time_to_elim_eval.jsonl"
DEFAULT_COMBINED_FIG = FIGURES_DIR / "paper_attacker_time_to_full_elim_best_weights.png"


def _defenders_won(row: dict) -> bool:
    """Defender success in env is recorded as ``winner == \"red\"``."""
    return str(row.get("winner") or "") == "red"


def _episode_time_to_defender_win(
    row: dict,
    max_steps: int,
    lost_handling: str,
) -> tuple[float | None, bool]:
    """(time for aggregation, defenders_won)."""
    if _defenders_won(row):
        st = row.get("steps_total")
        if st is not None:
            return float(st), True
        return float(max_steps), True
    if lost_handling == "conditional":
        return None, False
    if lost_handling == "censor":
        return float(max_steps), False
    raise ValueError(f"unknown lost_handling: {lost_handling!r}")


def plot_time_to_full_elim(
    log_path: Path,
    *,
    attacker_counts: tuple[int, ...] = DEFAULT_ATTACKER_COUNTS,
    defenders_min: int = 1,
    defenders_max: int = 10,
    max_steps: int = 500,
    lost_handling: str = "conditional",
    out_path: Path | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
    if lost_handling not in ("conditional", "censor"):
        raise ValueError("lost_handling must be 'conditional' or 'censor'")
    if not log_path.is_file() or not log_path.stat().st_size:
        raise FileNotFoundError(f"No eval log: {log_path}")

    rows = _load_kpi_rows(log_path)
    d_lo, d_hi = _clamp_def_range(defenders_min, defenders_max)
    out_dir = out_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_path or (out_dir / DEFAULT_COMBINED_FIG.name)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator

    from env.dogfight_env import MAX_TEAM_SIZE

    attacker_sizes_fixed = tuple(
        max(1, min(MAX_TEAM_SIZE, int(a))) for a in attacker_counts
    )
    if not attacker_sizes_fixed:
        return []

    warn_missing_best_weights_grid_cells(
        rows,
        blue_panel_sizes=attacker_sizes_fixed,
        red_min=d_lo,
        red_max=d_hi,
        context="best_weights_time_to_elim_plot",
    )

    n_panels = len(attacker_sizes_fixed)
    fig_w = max(12.0, 6.2 * n_panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 4.35), sharey=True, squeeze=False)
    axes_r = np.atleast_1d(axes).ravel()

    series_data: list[
        tuple[
            list[int],
            list[float],
            list[int],
            list[float],
        ]
    ] = []
    for n_attackers_fixed in attacker_sizes_fixed:
        xs_time: list[int] = []
        ys_mean: list[float] = []
        xs_frac: list[int] = []
        ys_def_win_rate: list[float] = []
        for n_defenders in range(d_lo, d_hi + 1):
            cell = [
                r
                for r in rows
                if int(r.get("red_team_size") or -1) == n_defenders
                and int(r.get("blue_team_size") or -1) == n_attackers_fixed
            ]
            xs_frac.append(n_defenders)
            xs_time.append(n_defenders)
            if not cell:
                ys_def_win_rate.append(float("nan"))
                ys_mean.append(float("nan"))
                continue

            times: list[float] = []
            n_win = 0
            for r in cell:
                if _defenders_won(r):
                    n_win += 1
                t, _ = _episode_time_to_defender_win(r, max_steps, lost_handling)
                if t is not None:
                    times.append(t)
            inv = 1.0 / float(len(cell))
            ys_def_win_rate.append(n_win * inv)

            if lost_handling == "conditional":
                ys_mean.append(float(np.mean(times)) if times else float("nan"))
            else:
                ys_mean.append(float(np.mean(times)))

        series_data.append((xs_time, ys_mean, xs_frac, ys_def_win_rate))

    all_y = [
        y
        for _, ys_mean, _, _ in series_data
        for y in ys_mean
        if np.isfinite(y)
    ]
    if all_y:
        y_lo = 0.0
        y_hi = max(all_y) * 1.12
    else:
        y_lo = 0.0
        y_hi = float(max_steps)

    for idx, n_attackers_fixed in enumerate(attacker_sizes_fixed):
        ax = axes_r[idx]
        xs_time, ys_mean, xs_frac, ys_def_win_rate = series_data[idx]
        ax2 = ax.twinx()
        lines: list = []
        labels: list[str] = []
        if xs_time:
            (ln,) = ax.plot(
                xs_time,
                ys_mean,
                "s-",
                color="#2980b9",
                markersize=7,
                linewidth=1.4,
                label="Defender win time (steps)",
            )
            lines.append(ln)
            labels.append("Defender win time (steps)")
        if xs_frac:
            ys_win_pct = [100.0 * v for v in ys_def_win_rate]
            (ln2,) = ax2.plot(
                xs_frac,
                ys_win_pct,
                "--",
                color="#7f8c8d",
                linewidth=1.2,
                label="Defender win rate (%)",
            )
            lines.append(ln2)
            labels.append("Defender win rate (%)")
        if lines:
            ax.legend(lines, labels, loc="lower right", fontsize=7)
        ax.set_xlabel("Defender Team Size N", fontsize=9)
        if idx == 0:
            ax.set_ylabel("Defender win time (steps)", fontsize=9)
        else:
            ax.set_ylabel("")
        ax.set_title(f"Attacker Count = {n_attackers_fixed}", fontsize=10)
        ax.set_xlim(0.5, d_hi + 0.5)
        ax.set_xticks(list(range(d_lo, d_hi + 1)))
        ax.set_ylim(y_lo, y_hi)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(axis="y", which="minor", left=True)
        ax.grid(True, alpha=0.3, which="major")
        ax2.set_ylim(-5.0, 105.0)
        if idx == n_panels - 1:
            ax2.set_ylabel("Defender win rate (%)", fontsize=9, color="#34495e")
            ax2.tick_params(axis="y", labelcolor="#34495e", labelright=True, right=True)
        else:
            ax2.set_ylabel("")
            ax2.tick_params(axis="y", labelright=False, right=False)

    fig.suptitle("Defender Win Time vs Defender Team Size", fontsize=12, y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    savefig_atomic(fig, dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {dest}", flush=True)
    return [dest]


def main() -> None:
    p = argparse.ArgumentParser(
        description="Defender win time & defender win rate vs defender team size; see module docstring.",
    )
    p.add_argument("--episodes-per-cell", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--defenders-min",
        type=int,
        default=1,
        help="Minimum defender team size N on x-axis (env red_team_size).",
    )
    p.add_argument(
        "--defenders-max",
        type=int,
        default=10,
        help="Maximum defender team size N on x-axis (env red_team_size).",
    )
    p.add_argument(
        "--attackers",
        type=str,
        default="1,5",
        help="Attacker roster sizes for each subplot, comma-separated (env blue_team_size).",
    )
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--num-targets", type=int, default=3)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument(
        "--lost-handling",
        choices=("conditional", "censor"),
        default="conditional",
        help="How to treat episodes that are not defender wins (see module docstring).",
    )
    p.add_argument("--plot-only", action="store_true")
    p.add_argument(
        "--top-up",
        action="store_true",
        help="Append only missing rollouts per cell; do not truncate the eval JSONL.",
    )
    args = p.parse_args()

    attacker_sizes = tuple(int(x.strip()) for x in args.attackers.split(",") if x.strip())
    if not attacker_sizes:
        raise SystemExit("--attackers must list at least one integer")

    log_path = args.log or DEFAULT_LOG
    if not args.plot_only:
        run_best_weights_kill_eval(
            args.episodes_per_cell,
            args.seed,
            log_path=log_path,
            weights_path=args.weights,
            defenders_min=args.defenders_min,
            defenders_max=args.defenders_max,
            attacker_counts=attacker_sizes,
            max_steps=args.max_steps,
            num_targets=args.num_targets,
            device=args.device,
            top_up=args.top_up,
        )
    plot_time_to_full_elim(
        log_path,
        attacker_counts=attacker_sizes,
        defenders_min=args.defenders_min,
        defenders_max=args.defenders_max,
        max_steps=args.max_steps,
        lost_handling=args.lost_handling,
        out_path=args.out,
        out_dir=FIGURES_DIR,
    )


if __name__ == "__main__":
    main()
