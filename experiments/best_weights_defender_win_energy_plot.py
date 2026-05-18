"""
Inference-only rollouts: **mean defender energy remaining on defender wins** vs **defender team size (N)**,
with **attacker** count **fixed** per panel (default **1** and **5**), matching ``paper_team_size_win_rates.png`` style.

**Paper naming:** *defenders* = trained side (*red* in env); *attackers* = opposing force (*blue* in env).
The x-axis **N** sweeps **defender roster size** (``red_team_size``). Each subplot fixes **attacker** roster size
(``blue_team_size``, from ``--attackers``).

**Energy** is ``red_collective_energy_remaining``: episode-end **mean** over defender agents of
``clip(lifetime / base_lifetime_sec, 0, 1)``. The solid curve is that mean × 100 (percent) on
defender-win episodes only.

``blue_collective_energy_remaining`` is still logged for the attacker team; this figure uses defender energy.

Requires ``red_collective_energy_remaining`` in KPI lines. Older logs omit it (solid curve NaN).

Outputs:
  experiment_results/best_weights_defender_win_energy_eval.jsonl
  experiment_results/figures/paper_defender_win_collective_energy_best_weights.png

Run from repo root:
  python3 -m experiments.best_weights_defender_win_energy_plot
  python3 -m experiments.best_weights_defender_win_energy_plot --top-up --seed 1
  python3 -m experiments.best_weights_defender_win_energy_plot --plot-only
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

DEFAULT_LOG = RESULTS_DIR / "best_weights_defender_win_energy_eval.jsonl"
DEFAULT_COMBINED_FIG = FIGURES_DIR / "paper_defender_win_collective_energy_best_weights.png"


def _defenders_won(row: dict) -> bool:
    return str(row.get("winner") or "") == "red"


_LEGACY_ENERGY_SUM_EPS = 1e-9


def _mean_defender_energy_frac_on_defender_win(row: dict) -> float | None:
    if not _defenders_won(row):
        return None
    raw = row.get("red_collective_energy_remaining")
    if raw is None or raw == "":
        return None
    v = float(raw)
    n_def = int(row.get("red_team_size") or 0)
    if v > 1.0 + _LEGACY_ENERGY_SUM_EPS and n_def > 0:
        v /= float(n_def)
    return float(max(0.0, min(1.0, v)))


def plot_defender_win_collective_energy(
    log_path: Path,
    *,
    attacker_counts: tuple[int, ...] = DEFAULT_ATTACKER_COUNTS,
    defenders_min: int = 1,
    defenders_max: int = 10,
    out_path: Path | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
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
        context="best_weights_defender_win_energy_plot",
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
        xs_e: list[int] = []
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
            xs_e.append(n_defenders)
            if not cell:
                ys_def_win_rate.append(float("nan"))
                ys_mean.append(float("nan"))
                continue

            n_def_wins = 0
            energ_win: list[float] = []
            for r in cell:
                if _defenders_won(r):
                    n_def_wins += 1
                    e = _mean_defender_energy_frac_on_defender_win(r)
                    if e is not None:
                        energ_win.append(e)
            inv = 1.0 / float(len(cell))
            ys_def_win_rate.append(n_def_wins * inv)

            if energ_win:
                ys_mean.append(float(np.mean(energ_win)))
            else:
                ys_mean.append(float("nan"))

        series_data.append((xs_e, ys_mean, xs_frac, ys_def_win_rate))

    y_lo, y_hi = -5.0, 105.0

    for idx, n_attackers_fixed in enumerate(attacker_sizes_fixed):
        ax = axes_r[idx]
        xs_e, ys_mean, xs_frac, ys_def_win_rate = series_data[idx]
        ax2 = ax.twinx()
        lines: list = []
        labels: list[str] = []
        if xs_e:
            ys_energy_pct = [100.0 * v for v in ys_mean]
            (ln,) = ax.plot(
                xs_e,
                ys_energy_pct,
                "s-",
                color="#2980b9",
                markersize=7,
                linewidth=1.4,
                label="Mean defender energy on defender win (%)",
            )
            lines.append(ln)
            labels.append("Mean defender energy on defender win (%)")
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
            ax.set_ylabel("Mean defender energy on defender win (%)", fontsize=9)
        else:
            ax.set_ylabel("")
        ax.set_title(f"Attacker Count = {n_attackers_fixed}", fontsize=10)
        ax.set_xlim(0.5, d_hi + 0.5)
        ax.set_xticks(list(range(d_lo, d_hi + 1)))
        ax.set_ylim(y_lo, y_hi)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(axis="y", which="minor", left=True)
        ax.grid(True, alpha=0.3, which="major")
        ax2.set_ylim(y_lo, y_hi)
        if idx == n_panels - 1:
            ax2.set_ylabel("Defender win rate (%)", fontsize=9, color="#34495e")
            ax2.tick_params(axis="y", labelcolor="#34495e", labelright=True, right=True)
        else:
            ax2.set_ylabel("")
            ax2.tick_params(axis="y", labelright=False, right=False)

    fig.suptitle(
        "Defender Mean Energy Remaining on Win vs Defender Team Size",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    savefig_atomic(fig, dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {dest}", flush=True)
    return [dest]


def main() -> None:
    p = argparse.ArgumentParser(
        description="Defender energy on defender wins vs defender team size; see module docstring.",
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
    plot_defender_win_collective_energy(
        log_path,
        attacker_counts=attacker_sizes,
        defenders_min=args.defenders_min,
        defenders_max=args.defenders_max,
        out_path=args.out,
        out_dir=FIGURES_DIR,
    )


if __name__ == "__main__":
    main()
