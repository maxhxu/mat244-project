#!/usr/bin/env python3
"""Fit and plot the three-compartment proliferation-feedback model.

The script reproduces the *analysis* behind Figure 1 rather than drawing
hand-shaped curves.  It:

1. reads the digitized Burridge Supplementary Figure 10 data;
2. clips the small negative day-15 POU5F1 digitization artifact to zero;
3. normalizes each marker by its observed maximum;
4. numerically solves the stated three-compartment ODE;
5. fits the nine kinetic parameters with bounded multistart least squares;
6. profiles one linear observation scale per marker, y_j = s_j x_j;
7. saves the figure and a text file containing parameters and diagnostics.

Because the supplied CSV does not contain the source standard deviations, the
fit is unweighted.  Do not describe it as weighted least squares unless the
error-bar values are added to the dataset.

Run, for example:

    python figure1_proliferation_feedback_fit.py \
        --csv burridge_timecourse.csv \
        --output-dir figure1_output \
        --starts 8

Dependencies: numpy, scipy, matplotlib
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


PARAMETER_NAMES = (
    "f1",
    "f2",
    "p1max",
    "p2max",
    "K",
    "m",
    "mu1",
    "mu2",
    "mu3",
)

MARKER_NAMES = ("POU5F1", "NKX2-5", "TNNT2")
STATE_NAMES = ("P", "CP", "CM")
COLORS = ("#2B6CB0", "#B91C2B", "#15964B")


@dataclass
class FitResult:
    theta: np.ndarray
    observation_scales: np.ndarray
    prediction_at_data: np.ndarray
    residuals: np.ndarray
    jacobian: np.ndarray
    cost: float
    nfev: int
    successful_starts: int
    all_start_rss: list[float]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Fit the proliferation-feedback ODE and create Figure 1."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=script_dir / "burridge_timecourse.csv",
        help="Path to burridge_timecourse.csv (default: next to this script).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir,
        help="Directory for the PNG and fit summary.",
    )
    parser.add_argument(
        "--starts",
        type=int,
        default=8,
        help="Number of random optimization starts (default: 8).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=244,
        help="Random seed for reproducible multistart fitting.",
    )
    parser.add_argument(
        "--max-nfev",
        type=int,
        default=350,
        help="Maximum residual evaluations per start (default: 350).",
    )
    return parser.parse_args()


def load_and_normalize(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return observation days, normalized data, and original marker maxima."""
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    required = {"day", "POU5F1", "NKX2_5", "TNNT2"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(
            "CSV must contain columns: day, POU5F1, NKX2_5, TNNT2"
        )

    days = np.array([float(row["day"]) for row in rows], dtype=float)
    raw = np.array(
        [
            [
                float(row["POU5F1"]),
                float(row["NKX2_5"]),
                float(row["TNNT2"]),
            ]
            for row in rows
        ],
        dtype=float,
    )

    order = np.argsort(days)
    days = days[order]
    raw = raw[order]

    # Relative gene expression cannot be negative.  The only negative value in
    # the supplied digitization is POU5F1 = -0.0015 at day 15.
    raw = np.maximum(raw, 0.0)
    marker_maxima = raw.max(axis=0)
    if np.any(marker_maxima <= 0.0):
        raise ValueError("Each marker must contain at least one positive value.")

    normalized = raw / marker_maxima
    return days, normalized, marker_maxima


def ode_rhs(_time: float, state: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Three-compartment proliferation-feedback model from Section 4.1."""
    f1, f2, p1max, p2max, K, m, mu1, mu2, mu3 = theta
    x1, x2, x3 = state

    # Protect the Hill calculation from tiny negative integration roundoff.
    x3_nonnegative = max(float(x3), 0.0)
    hill_denominator = 1.0 + (x3_nonnegative / K) ** m
    p1 = p1max / hill_denominator
    p2 = p2max / hill_denominator

    dx1 = ((2.0 * f1 - 1.0) * p1 - mu1) * x1
    dx2 = (
        ((2.0 * f2 - 1.0) * p2 - mu2) * x2
        + 2.0 * (1.0 - f1) * p1 * x1
    )
    dx3 = 2.0 * (1.0 - f2) * p2 * x2 - mu3 * x3
    return np.array([dx1, dx2, dx3], dtype=float)


def simulate(
    theta: np.ndarray, times: np.ndarray, initial_state: np.ndarray
) -> np.ndarray | None:
    """Numerically integrate the ODE and return rows [x1, x2, x3]."""
    solution = solve_ivp(
        fun=ode_rhs,
        t_span=(float(times[0]), float(times[-1])),
        y0=initial_state,
        t_eval=times,
        args=(theta,),
        method="LSODA",
        rtol=1e-6,
        atol=1e-9,
        max_step=0.25,
    )
    if not solution.success or solution.y.shape[1] != len(times):
        return None

    prediction = solution.y.T
    if not np.all(np.isfinite(prediction)) or np.max(np.abs(prediction)) > 1e8:
        return None
    return prediction


def profile_observation_scales(
    state_prediction: np.ndarray, observed: np.ndarray
) -> np.ndarray:
    """Least-squares estimates of positive marker scales in y_j = s_j x_j."""
    numerator = np.sum(state_prediction * observed, axis=0)
    denominator = np.sum(state_prediction**2, axis=0)
    scales = numerator / np.maximum(denominator, 1e-14)
    return np.maximum(scales, 1e-12)


def residual_vector(
    theta: np.ndarray,
    days: np.ndarray,
    observed: np.ndarray,
    initial_state: np.ndarray,
) -> np.ndarray:
    state_prediction = simulate(theta, days, initial_state)
    if state_prediction is None or np.any(state_prediction < -1e-7):
        return np.full(observed.size, 1e4, dtype=float)

    scales = profile_observation_scales(state_prediction, observed)
    observed_prediction = state_prediction * scales
    return (observed_prediction - observed).ravel()


def random_start(rng: np.random.Generator) -> np.ndarray:
    """Generate one biologically bounded starting point."""
    return np.array(
        [
            rng.uniform(0.10, 0.95),  # f1
            rng.uniform(0.10, 0.95),  # f2
            10.0 ** rng.uniform(-2.0, 0.5),  # p1max
            10.0 ** rng.uniform(-2.0, 0.5),  # p2max
            10.0 ** rng.uniform(-2.0, 0.4),  # K
            rng.uniform(0.6, 5.0),  # m
            10.0 ** rng.uniform(-2.5, 0.3),  # mu1
            10.0 ** rng.uniform(-2.5, 0.3),  # mu2
            10.0 ** rng.uniform(-2.5, 0.3),  # mu3
        ],
        dtype=float,
    )


def fit_model(
    days: np.ndarray,
    observed: np.ndarray,
    starts: int,
    seed: int,
    max_nfev: int,
) -> FitResult:
    if starts < 1:
        raise ValueError("--starts must be at least 1")

    initial_state = observed[0].copy()
    lower = np.array(
        [0.005, 0.005, 0.001, 0.001, 0.005, 0.5, 0.001, 0.001, 0.001]
    )
    upper = np.array(
        [0.995, 0.995, 5.0, 5.0, 5.0, 6.0, 3.0, 3.0, 3.0]
    )

    rng = np.random.default_rng(seed)
    candidates = []
    all_rss: list[float] = []

    for start_number in range(1, starts + 1):
        x0 = np.clip(random_start(rng), lower + 1e-8, upper - 1e-8)
        result = least_squares(
            residual_vector,
            x0=x0,
            bounds=(lower, upper),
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
        all_rss.append(rss)
        if np.isfinite(rss):
            candidates.append((rss, result))
        print(
            f"start {start_number:>2}/{starts}: "
            f"RSS={rss:.6g}, nfev={result.nfev}, success={result.success}"
        )

    if not candidates:
        raise RuntimeError("Every optimization start failed.")

    candidates.sort(key=lambda item: item[0])
    _, best = candidates[0]
    state_prediction = simulate(best.x, days, initial_state)
    if state_prediction is None:
        raise RuntimeError("Best parameter set could not be simulated.")

    scales = profile_observation_scales(state_prediction, observed)
    prediction = state_prediction * scales
    residuals = prediction - observed

    return FitResult(
        theta=best.x,
        observation_scales=scales,
        prediction_at_data=prediction,
        residuals=residuals,
        jacobian=best.jac,
        cost=float(best.cost),
        nfev=int(best.nfev),
        successful_starts=len(candidates),
        all_start_rss=sorted(all_rss),
    )


def save_summary(
    output_path: Path,
    fit: FitResult,
    marker_maxima: np.ndarray,
) -> None:
    rss = float(np.sum(fit.residuals**2))
    overall_rmse = float(np.sqrt(np.mean(fit.residuals**2)))
    marker_rmse = np.sqrt(np.mean(fit.residuals**2, axis=0))
    singular_values = np.linalg.svd(fit.jacobian, compute_uv=False)
    condition_number = (
        float(singular_values[0] / singular_values[-1])
        if singular_values[-1] > 0.0
        else float("inf")
    )

    lines = [
        "Figure 1 proliferation-feedback fit summary",
        "============================================",
        "",
        "Preprocessing",
        "-------------",
        "POU5F1 day-15 negative digitization artifact clipped to zero.",
        "Each marker normalized by its observed maximum.",
        "No SD columns were supplied, so ordinary (unweighted) least squares was used.",
        "Observation model: y_j(t) = s_j x_j(t) + epsilon_j(t).",
        "",
        "Observed maxima before normalization",
        "-------------------------------------",
    ]
    lines.extend(
        f"{marker}: {value:.10g}"
        for marker, value in zip(MARKER_NAMES, marker_maxima)
    )
    lines.extend(["", "Fitted kinetic parameters", "-------------------------"])
    lines.extend(
        f"{name}: {value:.10g}" for name, value in zip(PARAMETER_NAMES, fit.theta)
    )
    lines.extend(["", "Fitted observation scales", "-------------------------"])
    lines.extend(
        f"s_{marker}: {value:.10g}"
        for marker, value in zip(MARKER_NAMES, fit.observation_scales)
    )
    lines.extend(
        [
            "",
            "Fit diagnostics",
            "---------------",
            f"RSS: {rss:.10g}",
            f"overall normalized RMSE: {overall_rmse:.10g}",
            f"successful starts: {fit.successful_starts}",
            f"best-fit nfev: {fit.nfev}",
            "per-marker normalized RMSE:",
        ]
    )
    lines.extend(
        f"  {marker}: {value:.10g}"
        for marker, value in zip(MARKER_NAMES, marker_rmse)
    )
    lines.extend(
        [
            "Jacobian singular values:",
            "  " + ", ".join(f"{value:.6g}" for value in singular_values),
            f"Jacobian condition number: {condition_number:.10g}",
            "all multistart RSS values:",
            "  " + ", ".join(f"{value:.8g}" for value in fit.all_start_rss),
            "",
            "Interpretation warning",
            "----------------------",
            "A visually acceptable trajectory fit does not establish parameter identifiability.",
            "Use the Jacobian/FIM and profile likelihood before interpreting individual rates.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_figure(
    output_path: Path,
    days: np.ndarray,
    observed: np.ndarray,
    fit: FitResult,
) -> None:
    dense_days = np.linspace(float(days[0]), float(days[-1]), 500)
    state_dense = simulate(fit.theta, dense_days, observed[0].copy())
    if state_dense is None:
        raise RuntimeError("Could not simulate the dense best-fit trajectory.")
    prediction_dense = state_dense * fit.observation_scales

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12.4, 7.6), constrained_layout=False)

    for index, (state, marker, color) in enumerate(
        zip(STATE_NAMES, MARKER_NAMES, COLORS)
    ):
        ax.plot(
            dense_days,
            prediction_dense[:, index],
            color=color,
            linewidth=2.8,
            label=f"{state} ({marker}) model",
            zorder=2,
        )
        ax.scatter(
            days,
            observed[:, index],
            s=68,
            color=color,
            edgecolor="black",
            linewidth=0.8,
            label=f"{state} ({marker}) data",
            zorder=3,
        )

    overall_rmse = float(np.sqrt(np.mean(fit.residuals**2)))
    ax.set_title(
        "Figure 1. Proliferation-feedback model vs. Burridge Supplementary Fig. 10",
        fontsize=16,
        pad=14,
    )
    ax.set_xlabel("Day of differentiation", fontsize=13)
    ax.set_ylabel("Normalized marker level", fontsize=13)
    ax.set_xlim(float(days[0]) - 0.75, float(days[-1]) + 0.75)
    upper_y = max(1.12, float(np.nanmax(prediction_dense)) + 0.06)
    ax.set_ylim(-0.05, upper_y)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.24, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#2F2F2F")
        spine.set_linewidth(1.0)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=True,
        fontsize=10.5,
    )
    fig.text(
        0.5,
        0.025,
        (
            "Unweighted least-squares fit; each marker normalized by its observed maximum; "
            f"overall normalized RMSE = {overall_rmse:.3f}."
        ),
        ha="center",
        fontsize=10,
        color="#3F3F3F",
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.12)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.csv.exists():
        raise FileNotFoundError(
            f"CSV not found: {args.csv}\n"
            "Pass its location with --csv /path/to/burridge_timecourse.csv"
        )

    days, observed, marker_maxima = load_and_normalize(args.csv)
    fit = fit_model(
        days=days,
        observed=observed,
        starts=args.starts,
        seed=args.seed,
        max_nfev=args.max_nfev,
    )

    figure_path = args.output_dir / "figure1_proliferation_feedback_fit.png"
    summary_path = args.output_dir / "figure1_fit_summary.txt"
    create_figure(figure_path, days, observed, fit)
    save_summary(summary_path, fit, marker_maxima)

    print(f"\nSaved figure: {figure_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
