#!/usr/bin/env python3
"""Create Figure 2: profile-likelihood curves for mu1 and K.

This script uses the same normalized Burridge time-course data, ODE system,
parameter bounds, and profiled observation scales as Figure 1.  At each fixed
value of mu1 or K, all eight remaining kinetic parameters are re-optimized.

The plotted statistic is the profile deviance

    D(theta) = N * log(RSS(theta) / RSS_min),

which is appropriate for ordinary least squares with an unknown common
Gaussian error variance.  The horizontal line at 3.84 is the usual 95%
one-parameter likelihood-ratio threshold.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from figure1_proliferation_feedback_fit import (
    PARAMETER_NAMES,
    load_and_normalize,
    random_start,
    residual_vector,
)


LOWER = np.array(
    [0.005, 0.005, 0.001, 0.001, 0.005, 0.5, 0.001, 0.001, 0.001],
    dtype=float,
)
UPPER = np.array(
    [0.995, 0.995, 5.0, 5.0, 5.0, 6.0, 3.0, 3.0, 3.0],
    dtype=float,
)

# Best result from a reproducible 16-start Figure 1 refit (seed 244).
BASELINE_GUESS = np.array(
    [
        0.9949999943,
        0.9949999959,
        2.662084931,
        1.776946892,
        0.7139126366,
        2.153439395,
        2.999969934,
        0.7125306558,
        0.3114886144,
    ],
    dtype=float,
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Generate profile-likelihood Figure 2 for mu1 and K."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=script_dir.parent / "project_sources" / "14-burridge_timecourse.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=script_dir)
    parser.add_argument("--points", type=int, default=21)
    parser.add_argument(
        "--random-restarts",
        type=int,
        default=1,
        help="Extra random starts at every fixed parameter value.",
    )
    parser.add_argument("--max-nfev", type=int, default=300)
    parser.add_argument("--seed", type=int, default=244)
    return parser.parse_args()


def fit_unconstrained(
    days: np.ndarray,
    observed: np.ndarray,
    initial_state: np.ndarray,
    rng: np.random.Generator,
    max_nfev: int,
) -> tuple[np.ndarray, float]:
    """Refine the multistart Figure 1 solution and return theta and RSS."""
    starts = [BASELINE_GUESS]
    starts.extend(random_start(rng) for _ in range(3))
    best_theta: np.ndarray | None = None
    best_rss = np.inf

    for x0 in starts:
        x0 = np.clip(x0, LOWER + 1e-9, UPPER - 1e-9)
        result = least_squares(
            residual_vector,
            x0=x0,
            bounds=(LOWER, UPPER),
            args=(days, observed, initial_state),
            method="trf",
            x_scale="jac",
            loss="linear",
            max_nfev=max_nfev,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        rss = float(np.sum(result.fun**2))
        if np.isfinite(rss) and rss < best_rss:
            best_theta = result.x.copy()
            best_rss = rss

    if best_theta is None:
        raise RuntimeError("The baseline optimization failed.")
    return best_theta, best_rss


def assemble_theta(
    free_values: np.ndarray, fixed_index: int, fixed_value: float
) -> np.ndarray:
    theta = np.empty(len(PARAMETER_NAMES), dtype=float)
    free_mask = np.arange(len(theta)) != fixed_index
    theta[fixed_index] = fixed_value
    theta[free_mask] = free_values
    return theta


def fixed_residuals(
    free_values: np.ndarray,
    fixed_index: int,
    fixed_value: float,
    days: np.ndarray,
    observed: np.ndarray,
    initial_state: np.ndarray,
) -> np.ndarray:
    theta = assemble_theta(free_values, fixed_index, fixed_value)
    return residual_vector(theta, days, observed, initial_state)


def optimize_fixed_value(
    fixed_index: int,
    fixed_value: float,
    start_thetas: list[np.ndarray],
    days: np.ndarray,
    observed: np.ndarray,
    initial_state: np.ndarray,
    max_nfev: int,
) -> tuple[np.ndarray, float]:
    free_mask = np.arange(len(PARAMETER_NAMES)) != fixed_index
    lower_free = LOWER[free_mask]
    upper_free = UPPER[free_mask]
    best_theta: np.ndarray | None = None
    best_rss = np.inf

    for theta0 in start_thetas:
        free0 = np.clip(
            theta0[free_mask], lower_free + 1e-9, upper_free - 1e-9
        )
        result = least_squares(
            fixed_residuals,
            x0=free0,
            bounds=(lower_free, upper_free),
            args=(
                fixed_index,
                fixed_value,
                days,
                observed,
                initial_state,
            ),
            method="trf",
            x_scale="jac",
            loss="linear",
            max_nfev=max_nfev,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        rss = float(np.sum(result.fun**2))
        if np.isfinite(rss) and rss < best_rss:
            best_theta = assemble_theta(result.x, fixed_index, fixed_value)
            best_rss = rss

    if best_theta is None:
        raise RuntimeError(
            f"Optimization failed for {PARAMETER_NAMES[fixed_index]}={fixed_value}."
        )
    return best_theta, best_rss


def profile_parameter(
    fixed_index: int,
    grid: np.ndarray,
    baseline_theta: np.ndarray,
    days: np.ndarray,
    observed: np.ndarray,
    initial_state: np.ndarray,
    rng: np.random.Generator,
    random_restarts: int,
    max_nfev: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Profile in both directions from the grid point nearest the baseline."""
    name = PARAMETER_NAMES[fixed_index]
    closest = int(np.argmin(np.abs(np.log(grid / baseline_theta[fixed_index]))))
    fitted_thetas: list[np.ndarray | None] = [None] * len(grid)
    rss_values = np.full(len(grid), np.nan)

    # Visit the central point, then continue separately toward each boundary.
    branches = [
        list(range(closest, -1, -1)),
        list(range(closest + 1, len(grid))),
    ]
    for branch_number, indices in enumerate(branches):
        warm_theta = baseline_theta.copy()
        for position in indices:
            fixed_value = float(grid[position])
            starts = [warm_theta, baseline_theta]
            starts.extend(random_start(rng) for _ in range(random_restarts))
            theta, rss = optimize_fixed_value(
                fixed_index,
                fixed_value,
                starts,
                days,
                observed,
                initial_state,
                max_nfev,
            )
            fitted_thetas[position] = theta
            rss_values[position] = rss
            warm_theta = theta
            print(
                f"{name:>3} profile {position + 1:>2}/{len(grid)}: "
                f"fixed={fixed_value:.6g}, RSS={rss:.9g}",
                flush=True,
            )

        # Ensure the outward branch starts from the global baseline, not from
        # the solution at the opposite boundary.
        if branch_number == 0:
            warm_theta = baseline_theta.copy()

    if not np.all(np.isfinite(rss_values)):
        raise RuntimeError(f"The {name} profile contains non-finite RSS values.")
    return grid, rss_values


def crosses_threshold(
    values: np.ndarray, deviance: np.ndarray, estimate: float, threshold: float
) -> tuple[bool, bool]:
    left = values < estimate
    right = values > estimate
    return bool(np.any(deviance[left] >= threshold)), bool(
        np.any(deviance[right] >= threshold)
    )


def main() -> None:
    args = parse_args()
    if args.points < 7:
        raise ValueError("--points must be at least 7")
    if args.random_restarts < 0:
        raise ValueError("--random-restarts cannot be negative")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    days, observed, _ = load_and_normalize(args.csv)
    initial_state = observed[0].copy()
    rng = np.random.default_rng(args.seed)

    baseline_theta, baseline_rss = fit_unconstrained(
        days, observed, initial_state, rng, args.max_nfev
    )
    print(f"baseline RSS={baseline_rss:.9g}", flush=True)
    for name, value in zip(PARAMETER_NAMES, baseline_theta):
        print(f"  {name}={value:.10g}", flush=True)

    mu1_index = PARAMETER_NAMES.index("mu1")
    k_index = PARAMETER_NAMES.index("K")

    mu1_grid = np.geomspace(LOWER[mu1_index], UPPER[mu1_index], args.points)
    k_grid = np.geomspace(LOWER[k_index], UPPER[k_index], args.points)

    mu1_values, mu1_rss = profile_parameter(
        mu1_index,
        mu1_grid,
        baseline_theta,
        days,
        observed,
        initial_state,
        rng,
        args.random_restarts,
        args.max_nfev,
    )
    k_values, k_rss = profile_parameter(
        k_index,
        k_grid,
        baseline_theta,
        days,
        observed,
        initial_state,
        rng,
        args.random_restarts,
        args.max_nfev,
    )

    # Protect against tiny numerical differences between unconstrained and
    # fixed-parameter optimizations by using the best RSS found anywhere.
    rss_min = float(min(baseline_rss, np.min(mu1_rss), np.min(k_rss)))
    n_observations = int(observed.size)
    mu1_deviance = n_observations * np.log(mu1_rss / rss_min)
    k_deviance = n_observations * np.log(k_rss / rss_min)
    mu1_deviance = np.maximum(mu1_deviance, 0.0)
    k_deviance = np.maximum(k_deviance, 0.0)

    threshold = 3.841458820694124
    mu1_cross = crosses_threshold(
        mu1_values, mu1_deviance, baseline_theta[mu1_index], threshold
    )
    k_cross = crosses_threshold(
        k_values, k_deviance, baseline_theta[k_index], threshold
    )

    csv_path = args.output_dir / "figure2_profile_likelihood_values.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["parameter", "fixed_value", "rss", "profile_deviance"])
        for value, rss, dev in zip(mu1_values, mu1_rss, mu1_deviance):
            writer.writerow(["mu1", f"{value:.12g}", f"{rss:.12g}", f"{dev:.12g}"])
        for value, rss, dev in zip(k_values, k_rss, k_deviance):
            writer.writerow(["K", f"{value:.12g}", f"{rss:.12g}", f"{dev:.12g}"])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)
    panels = [
        (
            axes[0],
            mu1_values,
            mu1_deviance,
            baseline_theta[mu1_index],
            r"$\mu_1$ (day$^{-1}$)",
            r"(a) Loss rate $\mu_1$",
            "#2B6CB0",
        ),
        (
            axes[1],
            k_values,
            k_deviance,
            baseline_theta[k_index],
            r"$K$ (normalized CM level)",
            r"(b) Feedback constant $K$",
            "#B91C2B",
        ),
    ]
    for axis, values, deviance, estimate, xlabel, title, color in panels:
        axis.plot(values, deviance, color=color, linewidth=2.4, marker="o", markersize=4)
        axis.axhline(
            threshold,
            color="#333333",
            linestyle="--",
            linewidth=1.5,
            label="95% threshold (3.84)",
        )
        axis.axvline(
            estimate,
            color="#777777",
            linestyle=":",
            linewidth=1.4,
            label="best estimate",
        )
        axis.set_xscale("log")
        axis.set_xlabel(xlabel)
        axis.set_title(title, fontsize=12)
        axis.grid(True, which="both", alpha=0.22)
        axis.set_ylim(bottom=0.0)
        axis.legend(loc="upper right", fontsize=9, frameon=True)

    axes[0].set_ylabel(r"Profile deviance, $N\log(\mathrm{RSS}/\mathrm{RSS}_{\min})$")
    fig.suptitle(
        "Figure 2. Profile-likelihood analysis of selected model parameters",
        fontsize=14,
        y=1.02,
    )

    png_path = args.output_dir / "figure2_profile_likelihood.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary_path = args.output_dir / "figure2_profile_likelihood_summary.txt"
    summary_path.write_text(
        "\n".join(
            [
                "Figure 2 profile-likelihood summary",
                "===================================",
                "",
                f"Number of normalized observations: {n_observations}",
                f"Reference RSS: {rss_min:.10g}",
                f"95% one-parameter threshold: {threshold:.6g}",
                "Statistic: N*log(RSS_profile/RSS_min)",
                "",
                f"mu1 best estimate: {baseline_theta[mu1_index]:.10g}",
                f"mu1 profile crosses threshold on left: {mu1_cross[0]}",
                f"mu1 profile crosses threshold on right: {mu1_cross[1]}",
                f"K best estimate: {baseline_theta[k_index]:.10g}",
                f"K profile crosses threshold on left: {k_cross[0]}",
                f"K profile crosses threshold on right: {k_cross[1]}",
                "",
                "Interpretation:",
                "A parameter has a bounded 95% profile interval only when the",
                "curve crosses 3.84 on both sides of its minimum within the",
                "tested parameter bounds.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"saved figure: {png_path}")
    print(f"saved values: {csv_path}")
    print(f"saved summary: {summary_path}")


if __name__ == "__main__":
    main()
