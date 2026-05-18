"""
Run inference-only rollouts with train_weights_best.pkl and plot **mean Σ attacker kills ÷ attacker team size**
vs **defender team size** (1–10) with **attackers fixed** per subplot (``blue_team_size`` from ``--attackers``).
No training.

Outputs:
  experiment_results/best_weights_kill_eval.jsonl  (one KPI line per episode)
  experiment_results/figures/paper_attacker_kill_vs_defenders_best_weights.png  (one row, one subplot per attacker count)

Run from repo root:
  python3 -m experiments.best_weights_kill_time_plot
  python3 -m experiments.best_weights_kill_time_plot --episodes-per-cell 30 --defenders-max 10
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from env.dogfight_env import MAX_TEAM_SIZE, DogfightEnv

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiment_results"
FIGURES_DIR = RESULTS_DIR / "figures"
DEFAULT_LOG = RESULTS_DIR / "best_weights_kill_eval.jsonl"

DEFAULT_COMBINED_FIG = FIGURES_DIR / "paper_attacker_kill_vs_defenders_best_weights.png"

# Default: two subplots, fixed attacker (env blue / ``blue_team_size``) per panel.
DEFAULT_ATTACKER_COUNTS: tuple[int, ...] = (1, 5)


def _clamp_def_range(lo: int, hi: int) -> tuple[int, int]:
    a = max(1, min(MAX_TEAM_SIZE, int(lo)))
    b = max(a, min(MAX_TEAM_SIZE, int(hi)))
    return a, b


def warn_missing_best_weights_grid_cells(
    rows: list[dict],
    *,
    blue_panel_sizes: tuple[int, ...],
    red_min: int,
    red_max: int,
    context: str,
) -> None:
    """Stderr if any (red_team_size, blue_team_size) cell expected by plots has zero rows.

    Typical cause: eval JSONL was generated before the sweep layout changed (e.g. old logs only had
    red in ``{{1,5}}`` while the plot sweeps red over 1..10 with blue fixed per panel).
    """
    import sys

    missing: list[tuple[int, int]] = []
    for nb in blue_panel_sizes:
        for nr in range(red_min, red_max + 1):
            if not any(
                int(r.get("red_team_size") or -1) == nr
                and int(r.get("blue_team_size") or -1) == nb
                for r in rows
            ):
                missing.append((nr, nb))
    if not missing:
        return
    sample = ", ".join(f"(def={nr},att={nb})" for nr, nb in missing[:6])
    suffix = " …" if len(missing) > 6 else ""
    print(
        f"WARNING [{context}]: {len(missing)} grid cells missing in log (need all defender×attacker pairs). "
        "Charts will show gaps/NaN. Regenerate: run the module without --plot-only (add --top-up to fill). "
        f"Examples: {sample}{suffix}",
        file=sys.stderr,
        flush=True,
    )


def run_best_weights_kill_eval(
    episodes_per_cell: int,
    seed: int,
    *,
    log_path: Path | None = None,
    weights_path: Path | None = None,
    defenders_min: int = 1,
    defenders_max: int = 10,
    attacker_counts: tuple[int, ...] = DEFAULT_ATTACKER_COUNTS,
    max_steps: int = 500,
    num_targets: int = 3,
    device: str = "cpu",
    top_up: bool = False,
) -> Path:
    """Each cell is one (defender roster, attacker roster) pair in env terms ``(red_team_size, blue_team_size)``.

    **Sweep layout:** outer loop = fixed **attacker** team size (``blue_team_size``, one value per panel
    from ``attacker_counts``); inner loop = **defender** team size (``red_team_size``) from
    ``defenders_min`` … ``defenders_max``. Each pair runs ``episodes_per_cell`` episodes.

    If ``top_up`` is True and ``log_path`` already has KPI lines, only missing rollouts
    per (red_team_size, blue_team_size) are appended (log is not truncated).
    """
    log_path = log_path or DEFAULT_LOG
    log_path.parent.mkdir(parents=True, exist_ok=True)
    d_lo, d_hi = _clamp_def_range(defenders_min, defenders_max)
    blue_panel_sizes = tuple(
        max(1, min(MAX_TEAM_SIZE, int(a))) for a in attacker_counts
    )
    if not blue_panel_sizes:
        raise ValueError("attacker_counts must be non-empty")

    counts: dict[tuple[int, int], int] = {}
    if top_up and log_path.is_file() and log_path.stat().st_size:
        from collections import Counter

        c: Counter[tuple[int, int]] = Counter()
        for row in _load_kpi_rows(log_path):
            try:
                c[(int(row["red_team_size"]), int(row["blue_team_size"]))] += 1
            except (KeyError, TypeError, ValueError):
                continue
        counts = dict(c)
    else:
        log_path.write_text("", encoding="utf-8")

    root = ROOT
    if weights_path is None:
        best = root / "train_weights_best.pkl"
        if not best.is_file():
            raise FileNotFoundError("train_weights_best.pkl not found in repo root")
        weights_path = best

    with Path(weights_path).open("rb") as f:
        weights = pickle.load(f)
    from models.dogfight_inference import StandaloneDogfightPolicy

    policy = StandaloneDogfightPolicy(weights, device=device)
    from experiments.run_team_size_sweep import _env_config

    total_new = 0
    for n_blue in blue_panel_sizes:
        for n_red in range(d_lo, d_hi + 1):
            have = int(counts.get((n_red, n_blue), 0))
            need = max(0, int(episodes_per_cell) - have)
            if need == 0:
                continue
            if top_up:
                print(
                    f"Top-up cell env(red={n_red}, blue={n_blue}): +{need} episodes → {log_path.name}",
                    flush=True,
                )
            cfg = _env_config(n_red, n_blue, max_steps, num_targets)
            cfg["kpi_log_path"] = str(log_path)
            env = DogfightEnv(cfg)
            cell_rng = np.random.default_rng(
                int(np.uint32(seed + n_red * 1_009_003 + n_blue * 1_000_033))
            )
            for _ in range(need):
                ep_seed = int(cell_rng.integers(0, 2**31 - 1))
                obs, _ = env.reset(seed=ep_seed)
                done = False
                guard = 0
                while not done and guard < max_steps + 150:
                    actions = {
                        aid: policy.act(o, aid)
                        for aid, o in obs.items()
                        if str(aid).startswith("red")
                    }
                    obs, _, term, _, _ = env.step(actions)
                    done = bool(term.get("__all__", False))
                    guard += 1
                total_new += 1

    total_lines = len(_load_kpi_rows(log_path))
    if top_up:
        print(
            f"Top-up: +{total_new} episodes → {log_path} ({total_lines} lines)",
            flush=True,
        )
    else:
        print(f"Wrote {log_path} ({total_lines} episodes)", flush=True)
    return log_path


def _load_kpi_rows(log_path: Path) -> list[dict]:
    rows: list[dict] = []
    with log_path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _episode_red_kills_per_attacker(row: dict) -> float:
    """Σ attacker (red) credited kills ÷ attacker team size (can exceed 1.0)."""
    if "red_kills_per_attacker" in row and row.get("red_kills_per_attacker") not in (None, ""):
        return float(row["red_kills_per_attacker"])
    rk = float(row.get("red_kills") or 0)
    ra = max(1, int(row.get("red_team_size") or 1))
    return rk / ra


def plot_attacker_kill_vs_defender_count(
    log_path: Path,
    *,
    attacker_counts: tuple[int, ...] = DEFAULT_ATTACKER_COUNTS,
    defenders_min: int = 1,
    defenders_max: int = 10,
    out_path: Path | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
    """
    One row of subplots: x = defender team size, y = mean **Σ attacker kills ÷ attacker team size**
    per episode (same for every row in a cell). Saves a single PNG.
    """
    if not log_path.is_file() or not log_path.stat().st_size:
        raise FileNotFoundError(f"No eval log: {log_path}")

    rows = _load_kpi_rows(log_path)
    d_lo, d_hi = _clamp_def_range(defenders_min, defenders_max)
    blue_panel_sizes = tuple(
        max(1, min(MAX_TEAM_SIZE, int(a))) for a in attacker_counts
    )
    warn_missing_best_weights_grid_cells(
        rows,
        blue_panel_sizes=blue_panel_sizes,
        red_min=d_lo,
        red_max=d_hi,
        context="plot_attacker_kill_vs_defender_count",
    )
    if not blue_panel_sizes:
        return []
    out_dir = out_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_path or (out_dir / DEFAULT_COMBINED_FIG.name)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise RuntimeError("matplotlib required") from e

    from experiments.savefig_atomic import savefig_atomic

    n_panels = len(blue_panel_sizes)
    fig_w = max(12.0, 6.2 * n_panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 4.35), sharey=True, squeeze=False)
    axes_r = np.atleast_1d(axes).ravel()

    series: list[tuple[list[int], list[float]]] = []
    for n_blue in blue_panel_sizes:
        xs: list[int] = []
        ys: list[float] = []
        for n_red in range(d_lo, d_hi + 1):
            cell = [
                r
                for r in rows
                if int(r.get("red_team_size") or -1) == n_red
                and int(r.get("blue_team_size") or -1) == n_blue
            ]
            if not cell:
                continue
            vals = [_episode_red_kills_per_attacker(r) for r in cell]
            xs.append(n_red)
            ys.append(float(np.mean(vals)))
        series.append((xs, ys))

    ymax = 0.1
    for _, ys in series:
        if ys:
            ymax = max(ymax, max(ys) * 1.12)

    for idx, n_blue in enumerate(blue_panel_sizes):
        ax = axes_r[idx]
        xs, ys = series[idx]
        if xs:
            ax.plot(
                xs,
                ys,
                "s-",
                color="#c0392b",
                markersize=7,
                linewidth=1.4,
                label="Episode mean",
            )
        ax.set_xlabel("Defender Team Size N", fontsize=10)
        if idx == 0:
            ax.set_ylabel(
                "Σ attacker kills ÷ attacker team size\n(episode mean over rollouts)",
                fontsize=10,
            )
        ax.set_title(f"Attacker Count = {n_blue}", fontsize=11)
        ax.set_xlim(0.5, d_hi + 0.5)
        ax.set_xticks(list(range(d_lo, d_hi + 1)))
        ax.set_ylim(0.0, ymax)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        "Attacker Kills Normalized by Attacker Team Size vs Defender Team Size",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    savefig_atomic(fig, dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {dest}", flush=True)
    return [dest]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--episodes-per-cell",
        type=int,
        default=30,
        help="Monte Carlo episodes per (defender size × attacker size) cell",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--defenders-min", type=int, default=1, help="Min defender team size on x-axis (env red)")
    p.add_argument("--defenders-max", type=int, default=10, help="Max defender team size on x-axis (env red)")
    p.add_argument(
        "--attackers",
        type=str,
        default="1,5",
        help="Fixed attacker team sizes per subplot, comma-separated (env blue), e.g. 1,5",
    )
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--num-targets", type=int, default=3)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--weights", type=Path, default=None, help="Default: train_weights_best.pkl")
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None, help="Directory for combined PNG")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Combined figure path (default: {DEFAULT_COMBINED_FIG})",
    )
    p.add_argument("--plot-only", action="store_true")
    p.add_argument(
        "--top-up",
        action="store_true",
        help="Append only missing rollouts per (attacker, defender) cell; do not truncate log.",
    )
    args = p.parse_args()

    attackers = tuple(
        int(x.strip())
        for x in args.attackers.split(",")
        if x.strip()
    )
    if not attackers:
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
            attacker_counts=attackers,
            max_steps=args.max_steps,
            num_targets=args.num_targets,
            device=args.device,
            top_up=args.top_up,
        )
    plot_attacker_kill_vs_defender_count(
        log_path,
        attacker_counts=attackers,
        defenders_min=args.defenders_min,
        defenders_max=args.defenders_max,
        out_path=args.out,
        out_dir=args.out_dir or FIGURES_DIR,
    )


if __name__ == "__main__":
    main()
