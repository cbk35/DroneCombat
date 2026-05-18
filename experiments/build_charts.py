"""
Build publication-ready charts from experiment_results CSVs.

One image file per chart (no stacked subplots for A/B/C).

Run from repo root:
  python -m experiments.build_charts

Requires: matplotlib (pip install matplotlib)
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiment_results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Drone count range for all scenario plots: 2 to 20, every integer
DRONE_COUNTS = list(range(2, 21))  # 2, 3, ..., 20


def _set_drone_count_axis(ax):
    """Set x-axis to drone counts 2..20 with every integer tick shown."""
    ax.set_xticks(DRONE_COUNTS)
    ax.set_xticklabels(DRONE_COUNTS)
    ax.set_xlim(1.5, 20.5)


def _agg_by_key(rows: list[dict], key: str, value_key: str) -> tuple[list[float], list[float], list[float]]:
    """Group rows by key, compute mean and std of value_key. Returns (keys_sorted, means, stds)."""
    groups: dict[float, list[float]] = defaultdict(list)
    for r in rows:
        k = float(r[key])
        try:
            v = float(r[value_key])
        except (TypeError, ValueError, KeyError):
            continue
        groups[k].append(v)
    keys = sorted(groups.keys())
    means = [sum(groups[k]) / len(groups[k]) for k in keys]
    n = [len(groups[k]) for k in keys]
    stds = [
        (sum((x - means[i]) ** 2 for x in groups[k]) / max(1, n[i] - 1)) ** 0.5
        if n[i] > 1 else 0.0
        for i, k in enumerate(keys)
    ]
    return keys, means, stds


def _load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        r = csv.DictReader(f)
        return list(r)


def _load_csv_strip_nul(path: Path) -> list[dict]:
    """Load CSV from file that may contain NUL bytes (e.g. from interrupted writes)."""
    import io
    content = path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="replace")
    return list(csv.DictReader(io.StringIO(content)))


def _save_fig(fig, filename: str):
    path = FIGURES_DIR / filename
    from experiments.savefig_atomic import savefig_atomic

    savefig_atomic(fig, path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"Saved {path}")


def plot_scenario_a():
    path = RESULTS_DIR / "scenario_A_full_disconnect_reconnect_time.csv"
    if not path.exists():
        print(f"Skip A: {path} not found")
        return
    rows = _load_csv(path)
    import matplotlib.pyplot as plt

    # A1: time to reconnect
    keys, means, stds = _agg_by_key(rows, "num_agents", "time_to_reconnect_sec")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(keys, means, yerr=stds, capsize=3, marker="o", ms=5)
    ax.set_xlabel("Number of drones")
    ax.set_ylabel("Time to reconnect (s)")
    ax.set_title("Avg. Time to Reconnect When Fully Disconnected")
    ax.grid(True, alpha=0.3)
    _set_drone_count_axis(ax)
    plt.tight_layout()
    _save_fig(fig, "scenario_A_time_to_reconnect.png")

    # A2: fraction reconnected
    reconn_by_n: dict[float, list[int]] = defaultdict(list)
    for r in rows:
        n = float(r["num_agents"])
        reconn_by_n[n].append(int(r.get("reconnected", 0)))
    x = sorted(reconn_by_n.keys())
    reconn_frac = [sum(reconn_by_n[k]) / max(1, len(reconn_by_n[k])) for k in x]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x, reconn_frac, width=0.7, color="steelblue", alpha=0.8)
    ax.set_xlabel("Number of drones")
    ax.set_ylabel("Fraction reconnected")
    ax.set_ylim(0, 1.05)
    ax.set_title("Avg. Time to Reconnect When Divided into Two Groups")
    ax.grid(True, alpha=0.3, axis="y")
    _set_drone_count_axis(ax)
    plt.tight_layout()
    _save_fig(fig, "scenario_A_fraction_reconnected.png")


def plot_scenario_b():
    path = RESULTS_DIR / "scenario_B_single_failure_reconnect_time.csv"
    if not path.exists():
        print(f"Skip B: {path} not found")
        return
    rows = _load_csv(path)
    import matplotlib.pyplot as plt

    keys, means, stds = _agg_by_key(rows, "num_agents", "time_to_reconnect_sec")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(keys, means, yerr=stds, capsize=3, marker="o", ms=5)
    ax.set_xlabel("Number of drones")
    ax.set_ylabel("Time to reconnect (s)")
    ax.set_title("Avg. Time to Reconnect When a Single Node Fails")
    ax.grid(True, alpha=0.3)
    _set_drone_count_axis(ax)
    plt.tight_layout()
    _save_fig(fig, "scenario_B_time_to_reconnect.png")

def plot_scenario_c():
    path = RESULTS_DIR / "scenario_C_steady_state_600.csv"
    if not path.exists():
        print(f"Skip C: {path} not found")
        return
    rows = _load_csv(path)
    import matplotlib.pyplot as plt

    specs = [
        ("avg_reward_per_step_per_drone", "scenario_C_avg_reward_per_step_per_drone.png",
         "Avg. Reward Accrued per Step per Drone after 10 minutes (max 1)", None),
        ("connectivity_ratio_at_600", "scenario_C_connectivity_ratio.png",
         "Avg. Connectivity Ratio after 10 minutes (max 1)", (0, 1.05)),
        ("num_components_at_600", "scenario_C_num_components.png",
         "Avg. Number of Components after 10 minutes (min 1)", None),
    ]
    for col, fname, title, ylim in specs:
        keys, means, stds = _agg_by_key(rows, "num_agents", col)
        if col == "connectivity_ratio_at_600":
            means = [min(1.0, m) for m in means]
            stds = [min(s, 1.0 - m) for m, s in zip(means, stds)]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.errorbar(keys, means, yerr=stds, capsize=3, marker="o", ms=5)
        ax.set_xlabel("Number of drones")
        ax.set_ylabel(col.replace("_", " ").title())
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        if ylim is not None:
            ax.set_ylim(ylim)
        _set_drone_count_axis(ax)
        plt.tight_layout()
        _save_fig(fig, fname)


def plot_scenario_d():
    path = RESULTS_DIR / "scenario_D_battery_lifetime.csv"
    if not path.exists():
        print(f"Skip D: {path} not found")
        return
    rows = _load_csv(path)
    by_n_rep: dict[tuple[float, int], list[float]] = defaultdict(list)
    for r in rows:
        try:
            n = float(r["num_agents"])
            rep = int(r["repeat"])
            t = float(r["death_time_sec"])
        except (KeyError, TypeError, ValueError):
            continue
        by_n_rep[(n, rep)].append(t)
    run_means: dict[float, list[float]] = defaultdict(list)
    for (n, _), times in by_n_rep.items():
        run_means[n].append(sum(times) / len(times))
    keys = sorted(run_means.keys())
    means = [sum(run_means[k]) / len(run_means[k]) for k in keys]
    n_runs = [len(run_means[k]) for k in keys]
    stds = [
        (sum((x - means[i]) ** 2 for x in run_means[k]) / max(1, n_runs[i] - 1)) ** 0.5
        if n_runs[i] > 1 else 0.0
        for i, k in enumerate(keys)
    ]

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(keys, means, yerr=stds, capsize=3, marker="o", ms=5)
    ax.set_xlabel("Number of drones")
    ax.set_ylabel("Avg. Battery Lifetime (s)")
    ax.set_title("Avg. Battery Lifetime per Drone")
    ax.grid(True, alpha=0.3)
    _set_drone_count_axis(ax)
    plt.tight_layout()
    _save_fig(fig, "scenario_D_battery_lifetime.png")


def plot_components_time_series_10():
    """
    Plot avg number of components over time for n=10 with two initial conditions:
      - fully_disconnected
      - random
    """
    path = RESULTS_DIR / "scenario_components_10_num_components_over_time.csv"
    if not path.exists():
        print(f"Skip components-over-time: {path} not found")
        return
    rows = _load_csv(path)
    if not rows:
        return

    from collections import defaultdict
    import matplotlib.pyplot as plt

    # Aggregate: for each (init_type, step) compute mean num_components
    groups: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in rows:
        init_type = r.get("init_type", "")
        step = int(r.get("step", 0))
        try:
            v = float(r.get("num_components", 0.0))
        except (TypeError, ValueError):
            continue
        groups[(init_type, step)].append(v)

    init_types = sorted({it for (it, _) in groups.keys()})
    steps = sorted({s for (_, s) in groups.keys()})

    fig, ax = plt.subplots(figsize=(7, 4))
    for init_type in init_types:
        y = []
        x = []
        for s in steps:
            key = (init_type, s)
            if key not in groups:
                continue
            vals = groups[key]
            x.append(s)
            y.append(sum(vals) / len(vals))
        if not x:
            continue
        label = "Disconnected Placement" if init_type == "fully_disconnected" else "Random Placement"
        ax.plot(x, y, label=label)

    ax.set_xlabel("Step")
    ax.set_ylabel("Avg number of components")
    ax.set_title("No. of Components over Time (N=10)")
    ax.legend()
    plt.tight_layout()
    _save_fig(fig, "scenario_E_components_over_time.png")


# N values for multi-N components-over-time (must match run_study COMPONENTS_MULTI_N)
COMPONENTS_MULTI_N = [5, 10, 15, 20]


def plot_components_over_time_multi():
    """
    Four panels side by side: components over time for N=5, 10, 15, 20.
    Each panel: two lines (fully_disconnected vs random init).
    """
    path = RESULTS_DIR / "scenario_components_multi_over_time.csv"
    if not path.exists():
        print(f"Skip components-over-time multi: {path} not found")
        return
    try:
        rows = _load_csv(path)
    except csv.Error:
        rows = _load_csv_strip_nul(path)
    if not rows:
        return

    import matplotlib.pyplot as plt

    # (num_agents, init_type, step) -> list of num_components
    groups: dict[tuple[int, str, int], list[float]] = defaultdict(list)
    for r in rows:
        try:
            n = int(r.get("num_agents", 0))
            init_type = r.get("init_type", "")
            step = int(r.get("step", 0))
            v = float(r.get("num_components", 0.0))
        except (TypeError, ValueError):
            continue
        groups[(n, init_type, step)].append(v)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    for idx, n in enumerate(COMPONENTS_MULTI_N):
        ax = axes[idx]
        steps = sorted({s for (nn, _, s) in groups.keys() if nn == n})
        for init_type, label in [("fully_disconnected", "Disconnected init"), ("random", "Random init")]:
            x, y = [], []
            for s in steps:
                key = (n, init_type, s)
                if key not in groups:
                    continue
                vals = groups[key]
                x.append(s)
                y.append(sum(vals) / len(vals))
            if x:
                ax.plot(x, y, label=label)
        ax.set_xlabel("Step")
        ax.set_ylabel("Avg number of components" if idx == 0 else "")
        ax.set_title(f"N={n}")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_fig(fig, "scenario_E_components_over_time_multi.png")


def plot_battery_timeseries_10():
    """
    Plot, for n=10:
      - live drone count over time
      - avg battery level over time
      - cumulative collision deaths over time (overlay)
    for each initial condition (fully_disconnected vs random).
    """
    path = RESULTS_DIR / "scenario_battery_10_over_time.csv"
    if not path.exists():
        print(f"Skip battery-over-time: {path} not found")
        return
    rows = _load_csv(path)
    if not rows:
        return

    from collections import defaultdict
    import matplotlib.pyplot as plt

    # Group by init_type and step
    live_groups: dict[tuple[str, int], list[float]] = defaultdict(list)
    batt_groups: dict[tuple[str, int], list[float]] = defaultdict(list)
    coll_groups: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in rows:
        init_type = r.get("init_type", "")
        step = int(r.get("step", 0))
        try:
            num_active = float(r.get("num_active", 0.0))
            avg_batt = float(r.get("avg_battery_level", 0.0))
            cum_coll = float(r.get("cum_collision_deaths", 0.0))
        except (TypeError, ValueError):
            continue
        key = (init_type, step)
        live_groups[key].append(num_active)
        batt_groups[key].append(avg_batt)
        coll_groups[key].append(cum_coll)

    init_types = sorted({it for (it, _) in live_groups.keys()})
    steps = sorted({s for (_, s) in live_groups.keys()})

    for init_type in init_types:
        fig, ax1 = plt.subplots(figsize=(7, 4))
        x = []
        live_mean = []
        batt_mean = []
        coll_mean = []
        for s in steps:
            key = (init_type, s)
            if key not in live_groups:
                continue
            x.append(s)
            live_vals = live_groups[key]
            batt_vals = batt_groups.get(key, [])
            coll_vals = coll_groups.get(key, [])
            live_mean.append(sum(live_vals) / len(live_vals))
            batt_mean.append(sum(batt_vals) / len(batt_vals) if batt_vals else 0.0)
            coll_mean.append(sum(coll_vals) / len(coll_vals) if coll_vals else 0.0)

        if not x:
            continue

        ax1.plot(x, live_mean, label="Live drones", color="C0")
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Live drones & deaths", color="C0")
        ax1.tick_params(axis="y", labelcolor="C0")
        # Plot collision deaths on same axis (similar scale 0..10)
        ax1.plot(x, coll_mean, label="Collision deaths (cumul.)", color="C2", linestyle="--")
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(x, batt_mean, label="Avg. battery levels", color="C1")
        ax2.set_ylabel("Avg. battery level (fraction)", color="C1")
        ax2.tick_params(axis="y", labelcolor="C1")
        ax2.set_ylim(0, 1.05)

        title = "Energy & Survivability over Time (N=10, "
        title += "Disconnected init)" if init_type == "fully_disconnected" else "Random init)"
        fig.suptitle(title)

        # Build combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left")

        plt.tight_layout()
        fname = f"scenario_E_battery_{init_type}.png"
        _save_fig(fig, fname)

def plot_training_curves():
    path = RESULTS_DIR / "training_curves.csv"
    if not path.exists():
        print(f"Skip training curves: {path} not found (run python -m experiments.extract_training_curves)")
        return
    rows = _load_csv(path)
    if not rows:
        return
    import matplotlib.pyplot as plt
    exps = sorted(set(r.get("experiment", "") for r in rows))
    for exp in exps[:1]:
        sub = [r for r in rows if r.get("experiment") == exp]
        sub = sorted(sub, key=lambda r: (float(r.get("timesteps_total") or 0), float(r.get("iteration") or 0)))
        ts = [float(r.get("timesteps_total") or 0) for r in sub]
        ret = [float(r.get("ep_return_mean_per_drone") or 0) for r in sub]
        loss_raw = [r.get("total_loss") for r in sub]
        loss = []
        for x in loss_raw:
            try:
                loss.append(float(x))
            except (TypeError, ValueError):
                loss.append(None)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(ts, ret, color="C0")
        ax.set_xlabel("Timesteps total")
        ax.set_ylabel("Avg. Episode Reward Return per Drone")
        ax.set_title(f"Training: episode return — {exp}")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        _save_fig(fig, "training_episode_return.png")

        valid = [(t, L) for t, L in zip(ts, loss) if L is not None]
        if valid:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot([v[0] for v in valid], [v[1] for v in valid], color="C1")
            ax.set_xlabel("Timesteps total")
            ax.set_ylabel("Total loss")
            ax.set_title(f"Training: total loss — {exp}")
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            _save_fig(fig, "training_total_loss.png")


def main():
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        print("matplotlib not found. Install with: pip install matplotlib")
        return
    plot_scenario_a()
    plot_scenario_b()
    plot_scenario_c()
    plot_scenario_d()
    plot_components_time_series_10()
    plot_components_over_time_multi()
    plot_battery_timeseries_10()
    plot_training_curves()
    try:
        from experiments.paper_dogfight_charts import generate_figures

        generate_figures()
    except Exception as exc:
        print(f"[build_charts] dogfight KPI figures skipped: {exc}")
    print(f"All figures written to {FIGURES_DIR}")

if __name__ == "__main__":
    main()