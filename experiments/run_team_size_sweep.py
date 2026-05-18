"""
Team-size sweep: defence (blue) win rate vs team size when one team varies
(see --vary-min / --vary-max, default 1..10) and the opponent is fixed at 1 or 5.

Training-style asymmetry: blue = defenders (cargo only), red = attackers (armed only).

Four sweeps:
  1) variable_red_blue_1   — red varies, blue = 1 defender (cargo)
  2) variable_red_blue_5   — red varies, blue = 5 defenders
  3) variable_blue_red_1   — blue (cargo) varies, red = 1 attacker
  4) variable_blue_red_5   — blue varies, red = 5 attackers

Charts:
  - paper_team_size_win_rates.png — defence win rate (%)
  - paper_team_size_kill_rates.png — mean **red kill rate vs blues** (%): episode average of
    (sum of red agents' credited enemy kills) / blue_count (capped at 100%). Legacy CSV column
    red_enemy_kill_rate is the same metric and is accepted when replotting.

Default: **100** independent episode rollouts per (sweep × team size); override with `--episodes-per-cell`.

Writes:
  experiment_results/team_size_sweep.csv  (columns include red_kills_blue_rate, red_team_elim_rate, …)
  experiment_results/figures/paper_team_size_win_rates.png
  experiment_results/figures/paper_team_size_kill_rates.png

Run from repo root:
  python3 -m experiments.run_team_size_sweep --episodes-per-cell 100 --seed 0
  python3 -m experiments.run_team_size_sweep --vary-min 1 --vary-max 10
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
from pathlib import Path

import numpy as np

from env.dogfight_env import MAX_TEAM_SIZE, DogfightEnv


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiment_results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Opponent team size for the two "large opponent" quadrants (vs fixed opponent = 1).
LARGE_FIXED_OPPONENT = 5


def _env_config(red_n: int, blue_n: int, max_steps: int, num_targets: int) -> dict:
    red_n = int(max(1, min(MAX_TEAM_SIZE, red_n)))
    blue_n = int(max(1, min(MAX_TEAM_SIZE, blue_n)))
    return {
        "composition": {
            "blue": {
                "cargo": blue_n,
                "armed": 0,
                "interceptor": 0,
                "armed_interceptor": 0,
            },
            "red": {
                "cargo": 0,
                "armed": red_n,
                "interceptor": 0,
                "armed_interceptor": 0,
            },
        },
        "blue_team_size": blue_n,
        "red_team_size": red_n,
        "random_blue_cargo_each_episode": blue_n > 1,
        "random_blue_cargo_min": 1,
        "random_blue_cargo_max": blue_n,
        "max_steps": max_steps,
        "reward_scale": 0.1,
        "num_targets": num_targets,
        "kpi_log_path": "",
        "curriculum_enabled": False,
    }


def _rollout_episodes(
    env: DogfightEnv,
    policy,
    episodes: int,
    rng: np.random.Generator,
    max_steps: int,
) -> tuple[int, int, int, float, float, float]:
    """Returns wins and mean per-episode rates: red kills / blue_n, red elim, blue elim."""
    wr = wb = dr = 0
    sum_red_kills_blue = 0.0
    sum_red_elim = 0.0
    sum_blue_elim = 0.0
    for _ in range(episodes):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        obs, _ = env.reset(seed=ep_seed)
        red_n = len(env.red_ids)
        blue_n = len(env.blue_ids)
        done = False
        steps_guard = 0
        while not done and steps_guard < max_steps + 100:
            actions = {}
            for aid, o in obs.items():
                if str(aid).startswith("red"):
                    actions[aid] = policy.act(o, aid)
            obs, _, term, _, _ = env.step(actions)
            done = bool(term.get("__all__", False))
            steps_guard += 1
        w = str(env._winner or "")
        if w == "red":
            wr += 1
        elif w == "blue":
            wb += 1
        else:
            dr += 1
        rk = sum(env._cumulative_kills.get(a, 0) for a in env.red_ids)
        sum_red_kills_blue += min(1.0, float(rk) / float(blue_n)) if blue_n else 0.0
        red_alive_end = sum(1 for a in env.red_ids if env._is_alive(a))
        blue_alive_end = sum(1 for a in env.blue_ids if env._is_alive(a))
        re = (red_n - red_alive_end) / red_n if red_n else 0.0
        be = (blue_n - blue_alive_end) / blue_n if blue_n else 0.0
        sum_red_elim += min(1.0, max(0.0, re))
        sum_blue_elim += min(1.0, max(0.0, be))
    inv = 1.0 / float(episodes)
    return wr, wb, dr, sum_red_kills_blue * inv, sum_red_elim * inv, sum_blue_elim * inv


def _sweep_axis_meta() -> tuple[dict[str, str], list[str]]:
    L = LARGE_FIXED_OPPONENT
    titles = {
        "variable_red_blue_1": "Varying Attackers (Defender Count = 1)",
        f"variable_red_blue_{L}": f"Varying Attackers (Defender Count = {L})",
        "variable_blue_red_1": "Varying Defenders (Attacker Count = 1)",
        f"variable_blue_red_{L}": f"Varying Defenders (Attacker Count = {L})",
    }
    order = [
        "variable_red_blue_1",
        f"variable_red_blue_{L}",
        "variable_blue_red_1",
        f"variable_blue_red_{L}",
    ]
    return titles, order


def _plot_team_size_grid(
    rows: list[dict],
    *,
    value_key: str,
    y_label: str,
    series_label: str,
    suptitle: str,
    outfile: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skip team-size figure")
        return

    by_sweep: dict[str, list[dict]] = {}
    for r in rows:
        if value_key not in r or r.get(value_key) in (None, ""):
            continue
        by_sweep.setdefault(r["sweep"], []).append(r)

    if not by_sweep:
        print(f"[team_sweep] skip {outfile.name}: no rows with {value_key}")
        return

    all_counts = [int(r["varying_count"]) for r in rows]
    x_axis_hi = min(MAX_TEAM_SIZE, max(10, max(all_counts) if all_counts else 10))

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.25), sharex=False, sharey=True)
    titles, order = _sweep_axis_meta()
    axes_r = np.atleast_1d(axes).ravel()
    for i, (ax, sweep) in enumerate(zip(axes_r, order)):
        pts = sorted(by_sweep.get(sweep, []), key=lambda x: int(x["varying_count"]))
        if not pts:
            ax.set_title(titles.get(sweep, sweep), fontsize=10)
            ax.set_xticks(list(range(1, x_axis_hi + 1)))
            ax.set_xlim(0.5, x_axis_hi + 0.5)
            ax.set_ylim(-5.0, 105.0)
            ax.set_xlabel("Team Size (N)", fontsize=9)
            if i == 0:
                ax.set_ylabel(y_label, fontsize=9)
            continue
        x = [int(p["varying_count"]) for p in pts]
        y_pct = [100.0 * float(p[value_key]) for p in pts]
        ax.plot(x, y_pct, "s-", color="#2980b9", label=series_label)
        ax.set_ylim(-5.0, 105.0)
        ax.set_xticks(list(range(1, x_axis_hi + 1)))
        ax.set_xlim(0.5, x_axis_hi + 0.5)
        ax.set_xlabel("Team Size (N)", fontsize=9)
        if i == 0:
            ax.set_ylabel(y_label, fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")
        ax.set_title(titles.get(sweep, sweep), fontsize=10)
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    from experiments.savefig_atomic import savefig_atomic

    outfile.parent.mkdir(parents=True, exist_ok=True)
    savefig_atomic(fig, outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {outfile}")


def _plot_sweep(rows: list[dict]) -> None:
    L = LARGE_FIXED_OPPONENT
    _plot_team_size_grid(
        rows,
        value_key="blue_win_rate",
        y_label="Defenders Win Rate (%)",
        series_label="Defenders Win Rate (%)",
        suptitle=f"Defenders Win Rate per Team Size (Opponent Count Fixed)",
        outfile=FIGURES_DIR / "paper_team_size_win_rates.png",
    )


def _plot_sweep_kills(rows: list[dict]) -> None:
    L = LARGE_FIXED_OPPONENT
    _plot_team_size_grid(
        rows,
        value_key="red_kills_blue_rate",
        y_label="Red kills / blue team size (%)",
        series_label="Mean credited red kills ÷ blue_count",
        suptitle=(
            f"Defenders Kill Rate per Team Size (Opponent Count Fixed)",
            "mean per episode of Σ red cumulative kills / blue_count)"
        ),
        outfile=FIGURES_DIR / "paper_team_size_kill_rates.png",
    )


def plot_team_size_sweep_from_csv(csv_path: Path | None = None) -> None:
    """Regenerate paper_team_size_win_rates.png and paper_team_size_kill_rates.png from CSV."""
    csv_path = csv_path or (RESULTS_DIR / "team_size_sweep.csv")
    if not csv_path.exists():
        return
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["varying_count"] = int(r["varying_count"])
        r["red_win_rate"] = float(r["red_win_rate"])
        r["blue_win_rate"] = float(r["blue_win_rate"])
        r["draw_win_rate"] = float(r["draw_win_rate"])
        if r.get("red_kills_blue_rate") not in (None, ""):
            r["red_kills_blue_rate"] = float(r["red_kills_blue_rate"])
        # Legacy sweep column (same metric)
        if r.get("red_enemy_kill_rate") not in (None, "") and r.get("red_kills_blue_rate") in (None, ""):
            r["red_kills_blue_rate"] = float(r["red_enemy_kill_rate"])
        if r.get("red_team_elim_rate") not in (None, ""):
            r["red_team_elim_rate"] = float(r["red_team_elim_rate"])
        if r.get("blue_team_elim_rate") not in (None, ""):
            r["blue_team_elim_rate"] = float(r["blue_team_elim_rate"])
    if rows:
        _plot_sweep(rows)
        if any(r.get("red_kills_blue_rate") not in (None, "") for r in rows):
            _plot_sweep_kills(rows)
        print(f"Replotted team-size figures from {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes-per-cell",
        type=int,
        default=100,
        help="Monte Carlo episodes per (sweep, team size) cell (default 100)",
    )
    parser.add_argument("--vary-min", type=int, default=1, help="Minimum varying-team size (default 1)")
    parser.add_argument("--vary-max", type=int, default=10, help="Maximum varying-team size (default 10)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=int(os.environ.get("SWARMCON_MAX_STEPS", "500")))
    parser.add_argument("--num-targets", type=int, default=int(os.environ.get("SWARMCON_NUM_TARGETS", "3")))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate paper_team_size win/kill PNGs from team_size_sweep.csv",
    )
    args = parser.parse_args()
    vary_lo = max(1, min(MAX_TEAM_SIZE, int(args.vary_min)))
    vary_hi = max(vary_lo, min(MAX_TEAM_SIZE, int(args.vary_max)))

    if args.plot_only:
        plot_team_size_sweep_from_csv()
        return

    from experiments.resolve_eval_weights import resolve_eval_weights_path

    try:
        wpath = resolve_eval_weights_path(ROOT, args.weights)
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    print(f"[team_sweep] weights file: {wpath}", flush=True)

    from models.dogfight_inference import StandaloneDogfightPolicy

    with wpath.open("rb") as f:
        weights = pickle.load(f)
    policy = StandaloneDogfightPolicy(weights, device=args.device)

    rng = np.random.default_rng(args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "team_size_sweep.csv"
    rows_out: list[dict] = []
    eps = max(1, int(args.episodes_per_cell))

    L = LARGE_FIXED_OPPONENT
    sweep_specs = [
        ("variable_red_blue_1", "red", 1, lambda i: (i, 1)),
        (f"variable_red_blue_{L}", "red", L, lambda i, L=L: (i, L)),
        ("variable_blue_red_1", "blue", 1, lambda i: (1, i)),
        (f"variable_blue_red_{L}", "blue", L, lambda i, L=L: (L, i)),
    ]

    for sweep, varying_team, fixed_other, pair_fn in sweep_specs:
        for n in range(vary_lo, vary_hi + 1):
            red_n, blue_n = pair_fn(n)
            cfg = _env_config(red_n, blue_n, args.max_steps, args.num_targets)
            env = DogfightEnv(cfg)
            wr, wb, dr, rkb, red_elim, blue_elim = _rollout_episodes(env, policy, eps, rng, args.max_steps)
            rows_out.append({
                "sweep": sweep,
                "varying_team": varying_team,
                "other_team_fixed_size": fixed_other,
                "varying_count": n,
                "red_count": red_n,
                "blue_count": blue_n,
                "episodes": eps,
                "wins_red": wr,
                "wins_blue": wb,
                "draws": dr,
                "red_win_rate": round(wr / eps, 5),
                "blue_win_rate": round(wb / eps, 5),
                "draw_win_rate": round(dr / eps, 5),
                "red_kills_blue_rate": round(rkb, 5),
                "red_team_elim_rate": round(red_elim, 5),
                "blue_team_elim_rate": round(blue_elim, 5),
            })
            print(
                f"{sweep} n={n} R{red_n} B{blue_n} red={wr}/{eps} blue={wb}/{eps} draw={dr}/{eps} "
                f"redKillsBlue%={100.0 * rkb:.1f} redElim%={100.0 * red_elim:.1f} blueElim%={100.0 * blue_elim:.1f}",
                flush=True,
            )

    fieldnames = list(rows_out[0].keys()) if rows_out else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(f"Wrote {csv_path}")

    if not args.no_plot and rows_out:
        _plot_sweep(rows_out)
        _plot_sweep_kills(rows_out)


if __name__ == "__main__":
    main()
