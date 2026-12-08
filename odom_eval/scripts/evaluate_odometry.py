#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# Paths
# ============================================================

PACKAGE_DIR = Path(__file__).resolve().parents[1]

DATASET_FILE = PACKAGE_DIR / "dataset" / "ekf_eval.csv"

METRICS_DIR = PACKAGE_DIR / "results" / "metrics"
PLOTS_DIR = PACKAGE_DIR / "results" / "plots"

SUMMARY_FILE = METRICS_DIR / "evaluation_summary.csv"


# ============================================================
# Configuration
# ============================================================

RPE_INTERVAL = 1.0  # seconds

SCENARIO_NAMES = {
    1: "Straight Forward",
    2: "Straight Backward",
    3: "Counterclockwise Rotation",
    4: "Clockwise Rotation",
    5: "Circular Left",
    6: "Circular Right",
}


# ============================================================
# Required CSV columns
# ============================================================

REQUIRED_COLUMNS = [
    "scenario_id",
    "relative_time",

    "gt_relative_x",
    "gt_relative_y",
    "gt_relative_qz",
    "gt_relative_qw",

    "odom_relative_x",
    "odom_relative_y",
    "odom_relative_qz",
    "odom_relative_qw",
]


# ============================================================
# Utility Functions
# ============================================================

def wrap_angle(angle):
    """
    Wrap angle to [-pi, pi].
    """
    return np.arctan2(np.sin(angle), np.cos(angle))


def get_position(data, prefix):
    """
    Extract XY position.
    """

    x = data[f"{prefix}_relative_x"].to_numpy()
    y = data[f"{prefix}_relative_y"].to_numpy()

    return np.column_stack((x, y))


def get_yaw(data, prefix):
    """
    Extract yaw from planar quaternion.

    Assumes qx = qy = 0.
    """

    qz = data[f"{prefix}_relative_qz"].to_numpy()
    qw = data[f"{prefix}_relative_qw"].to_numpy()

    yaw = 2.0 * np.arctan2(qz, qw)

    return wrap_angle(yaw)


# ============================================================
# ATE Calculation
# ============================================================

def calculate_ate(gt_position, odom_position):
    """
    Absolute Trajectory Error.

    No additional trajectory alignment is performed.
    Both trajectories are already scenario-relative.
    """

    position_error = gt_position - odom_position

    error = np.linalg.norm(position_error, axis=1)

    return {
        "ATE RMSE (m)": np.sqrt(np.mean(error ** 2)),
        "ATE Mean (m)": np.mean(error),
        "ATE Max (m)": np.max(error),
    }


# ============================================================
# Yaw Error Calculation
# ============================================================

def calculate_yaw_error(gt_yaw, odom_yaw):
    """
    Wrapped yaw error.
    """

    yaw_error = wrap_angle(odom_yaw - gt_yaw)

    yaw_error_deg = np.rad2deg(yaw_error)

    return {
        "Yaw RMSE (deg)": np.sqrt(np.mean(yaw_error_deg ** 2)),
        "Yaw MAE (deg)": np.mean(np.abs(yaw_error_deg)),
        "Yaw Max (deg)": np.max(np.abs(yaw_error_deg)),
        "Yaw Final (deg)": yaw_error_deg[-1],
    }


# ============================================================
# Relative Pose Error (RPE)
# ============================================================

def calculate_rpe(
    timestamps,
    gt_position,
    odom_position,
    gt_yaw,
    odom_yaw,
    interval=1.0,
):
    """
    Calculate translational and rotational RPE.

    Relative motion is calculated over approximately
    the specified time interval.

    Translation is expressed in each trajectory's
    local starting frame.
    """

    translational_errors = []
    rotational_errors = []

    number_of_samples = len(timestamps)

    for i in range(number_of_samples):

        target_time = timestamps[i] + interval

        if target_time > timestamps[-1]:
            break

        j = np.searchsorted(timestamps, target_time)

        if j >= number_of_samples:
            break

        # Choose the closest timestamp
        if j > 0:

            previous_j = j - 1

            if abs(timestamps[previous_j] - target_time) < \
                    abs(timestamps[j] - target_time):

                j = previous_j

        if j <= i:
            continue

        # ----------------------------------------------------
        # Ground truth relative translation
        # ----------------------------------------------------

        gt_delta = gt_position[j] - gt_position[i]

        gt_rotation = np.array([
            [
                np.cos(gt_yaw[i]),
                np.sin(gt_yaw[i]),
            ],
            [
                -np.sin(gt_yaw[i]),
                np.cos(gt_yaw[i]),
            ],
        ])

        gt_relative_translation = gt_rotation @ gt_delta

        # ----------------------------------------------------
        # Odometry relative translation
        # ----------------------------------------------------

        odom_delta = odom_position[j] - odom_position[i]

        odom_rotation = np.array([
            [
                np.cos(odom_yaw[i]),
                np.sin(odom_yaw[i]),
            ],
            [
                -np.sin(odom_yaw[i]),
                np.cos(odom_yaw[i]),
            ],
        ])

        odom_relative_translation = odom_rotation @ odom_delta

        # ----------------------------------------------------
        # Translational RPE
        # ----------------------------------------------------

        translation_error = (
            odom_relative_translation
            - gt_relative_translation
        )

        translation_error_norm = np.linalg.norm(
            translation_error
        )

        translational_errors.append(
            translation_error_norm
        )

        # ----------------------------------------------------
        # Rotational RPE
        # ----------------------------------------------------

        gt_relative_yaw = wrap_angle(
            gt_yaw[j] - gt_yaw[i]
        )

        odom_relative_yaw = wrap_angle(
            odom_yaw[j] - odom_yaw[i]
        )

        rotational_error = wrap_angle(
            odom_relative_yaw - gt_relative_yaw
        )

        rotational_errors.append(
            np.rad2deg(rotational_error)
        )

    translational_errors = np.asarray(
        translational_errors
    )

    rotational_errors = np.asarray(
        rotational_errors
    )

    if len(translational_errors) == 0:

        return {
            "Translational RPE RMSE (m)": np.nan,
            "Translational RPE Mean (m)": np.nan,
            "Rotational RPE RMSE (deg)": np.nan,
            "Rotational RPE Mean (deg)": np.nan,
        }

    return {
        "Translational RPE RMSE (m)": np.sqrt(
            np.mean(translational_errors ** 2)
        ),

        "Translational RPE Mean (m)": np.mean(
            translational_errors
        ),

        "Rotational RPE RMSE (deg)": np.sqrt(
            np.mean(rotational_errors ** 2)
        ),

        "Rotational RPE Mean (deg)": np.mean(
            np.abs(rotational_errors)
        ),
    }


# ============================================================
# Calculate All Metrics
# ============================================================

def calculate_metrics(data):

    timestamps = data["relative_time"].to_numpy()

    gt_position = get_position(data, "gt")
    odom_position = get_position(data, "odom")

    gt_yaw = get_yaw(data, "gt")
    odom_yaw = get_yaw(data, "odom")

    # ATE
    ate_metrics = calculate_ate(
        gt_position,
        odom_position,
    )

    # Yaw error
    yaw_metrics = calculate_yaw_error(
        gt_yaw,
        odom_yaw,
    )

    # RPE
    rpe_metrics = calculate_rpe(
        timestamps,
        gt_position,
        odom_position,
        gt_yaw,
        odom_yaw,
        interval=RPE_INTERVAL,
    )

    metrics = {}

    metrics.update(ate_metrics)
    metrics.update(yaw_metrics)
    metrics.update(rpe_metrics)

    return metrics


# ============================================================
# XY Trajectory Plot
# ============================================================

def plot_trajectory(
    scenario_id,
    data,
    gt_position,
    odom_position,
):

    scenario_name = SCENARIO_NAMES.get(
        scenario_id,
        f"Scenario {scenario_id}",
    )

    scenario_plot_dir = (
        PLOTS_DIR / f"scenario_{scenario_id}"
    )

    scenario_plot_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    # Ground truth
    ax.plot(
        gt_position[:, 0],
        gt_position[:, 1],
        label="Ground Truth",
        linewidth=2,
    )

    # Odometry
    ax.plot(
        odom_position[:, 0],
        odom_position[:, 1],
        linestyle="--",
        label="Odometry",
        linewidth=2,
    )

    # Starting positions
    ax.scatter(
        gt_position[0, 0],
        gt_position[0, 1],
        marker="o",
        s=80,
        label="GT Start",
    )

    ax.scatter(
        odom_position[0, 0],
        odom_position[0, 1],
        marker="o",
        s=80,
        label="Odom Start",
    )

    # Ending positions
    ax.scatter(
        gt_position[-1, 0],
        gt_position[-1, 1],
        marker="x",
        s=100,
        label="GT End",
    )

    ax.scatter(
        odom_position[-1, 0],
        odom_position[-1, 1],
        marker="x",
        s=100,
        label="Odom End",
    )

    ax.set_title(
        f"{scenario_name}\nXY Trajectory"
    )

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")

    ax.axis("equal")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    output_file = (
        scenario_plot_dir / "01_xy_trajectory.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Trajectory saved: {output_file}")


# ============================================================
# SVG Metrics Table
# ============================================================

METRIC_COLUMNS = [
    "ATE RMSE (m)",
    "ATE Mean (m)",
    "ATE Max (m)",

    "Yaw RMSE (deg)",
    "Yaw MAE (deg)",
    "Yaw Max (deg)",
    "Yaw Final (deg)",

    "Translational RPE RMSE (m)",
    "Translational RPE Mean (m)",

    "Rotational RPE RMSE (deg)",
    "Rotational RPE Mean (deg)",
]


def format_metric(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.6f}"


def save_metrics_svg(
    title,
    metrics,
    output_file,
):

    rows = []

    for metric_name in METRIC_COLUMNS:

        value = metrics.get(
            metric_name,
            np.nan,
        )

        rows.append([
            metric_name,
            format_metric(value),
        ])

    fig_height = max(
        4.0,
        0.45 * len(rows) + 1.5,
    )

    fig, ax = plt.subplots(
        figsize=(10, fig_height)
    )

    ax.axis("off")

    ax.set_title(
        title,
        fontsize=16,
        fontweight="bold",
        pad=20,
    )

    table = ax.table(
        cellText=rows,
        colLabels=[
            "Metric",
            "Value",
        ],
        loc="center",
        cellLoc="center",
        colLoc="center",
    )

    table.auto_set_font_size(False)

    table.set_fontsize(11)

    table.scale(
        1.0,
        1.6,
    )

    # Adjust metric and value column widths
    for row in range(len(rows) + 1):

        table[(row, 0)].set_width(0.65)
        table[(row, 1)].set_width(0.35)

    fig.tight_layout()

    fig.savefig(
        output_file,
        format="svg",
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Metrics SVG saved: {output_file}")


# ============================================================
# Combined Metrics Table
# ============================================================

def save_combined_metrics_svg(summary, output_file):

    display_columns = [
        "Scenario",
        *METRIC_COLUMNS,
    ]

    table_data = summary[display_columns].copy()

    for metric in METRIC_COLUMNS:
        table_data[metric] = table_data[metric].apply(
            format_metric
        )

    table_data["Scenario"] = table_data["Scenario"].astype(str)

    number_of_rows = len(table_data)
    number_of_columns = len(display_columns)

    fig_width = max(18, number_of_columns * 2.2)
    fig_height = max(4, number_of_rows * 0.8 + 2)

    fig, ax = plt.subplots(
        figsize=(fig_width, fig_height)
    )

    ax.axis("off")

    ax.set_title(
        "Odometry Evaluation - All Scenarios",
        fontsize=18,
        fontweight="bold",
        pad=25,
    )

    table = ax.table(
        cellText=table_data.values,
        colLabels=table_data.columns,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 2.0)

    fig.tight_layout()

    fig.savefig(
        output_file,
        format="svg",
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Combined SVG saved: {output_file}")

# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("ODOMETRY EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    if not DATASET_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    data = pd.read_csv(DATASET_FILE)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # Clean data
    # --------------------------------------------------------

    data = data.dropna(
        subset=REQUIRED_COLUMNS
    )

    data["scenario_id"] = data["scenario_id"].astype(int)

    data["relative_time"] = pd.to_numeric(
        data["relative_time"],
        errors="coerce",
    )

    data = data.dropna(
        subset=["relative_time"]
    )

    data = data.sort_values(
        ["scenario_id", "relative_time"]
    )

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Evaluate each scenario
    # --------------------------------------------------------

    results = []

    scenario_ids = sorted(
        data["scenario_id"].unique()
    )

    for scenario_id in scenario_ids:

        scenario_data = data[
            data["scenario_id"] == scenario_id
        ].copy()

        scenario_data = scenario_data.sort_values(
            "relative_time"
        )

        scenario_name = SCENARIO_NAMES.get(
            scenario_id,
            f"Scenario {scenario_id}",
        )

        print("\n" + "=" * 70)

        print(
            f"Scenario {scenario_id}: "
            f"{scenario_name}"
        )

        print("=" * 70)

        if len(scenario_data) < 2:

            print(
                "Skipping scenario: "
                "insufficient samples."
            )

            continue

        # ----------------------------------------------------
        # Calculate metrics
        # ----------------------------------------------------

        metrics = calculate_metrics(
            scenario_data
        )

        timestamps = scenario_data[
            "relative_time"
        ].to_numpy()

        duration = (
            timestamps[-1] - timestamps[0]
        )

        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        result = {
            "Scenario ID": scenario_id,
            "Scenario": scenario_name,

            **metrics,

            "Samples": len(scenario_data),
            "Duration (s)": duration,
        }

        results.append(result)

        # ----------------------------------------------------
        # Print metrics
        # ----------------------------------------------------

        for metric_name in METRIC_COLUMNS:

            print(
                f"{metric_name:<38}: "
                f"{metrics[metric_name]:.6f}"
            )

        print(
            f"{'Samples':<38}: "
            f"{len(scenario_data)}"
        )

        print(
            f"{'Duration (s)':<38}: "
            f"{duration:.3f}"
        )

        # ----------------------------------------------------
        # Generate XY trajectory plot
        # ----------------------------------------------------

        gt_position = get_position(
            scenario_data,
            "gt",
        )

        odom_position = get_position(
            scenario_data,
            "odom",
        )

        plot_trajectory(
            scenario_id,
            scenario_data,
            gt_position,
            odom_position,
        )

        # ----------------------------------------------------
        # Generate scenario SVG metrics table
        # ----------------------------------------------------

        scenario_svg = (
            METRICS_DIR
            / f"scenario_{scenario_id}_metrics.svg"
        )

        save_metrics_svg(
            title=(
                f"Scenario {scenario_id}: "
                f"{scenario_name}"
            ),
            metrics=metrics,
            output_file=scenario_svg,
        )

    # ========================================================
    # Summary
    # ========================================================

    if not results:

        print(
            "No valid scenarios found."
        )

        return

    summary = pd.DataFrame(results)

    # --------------------------------------------------------
    # Calculate mean of scenario metrics
    # --------------------------------------------------------

    mean_metrics = {}

    for metric in METRIC_COLUMNS:

        mean_metrics[metric] = summary[
            metric
        ].mean()

    mean_result = {
        "Scenario ID": "Mean",
        "Scenario": "Mean of Scenarios",

        **mean_metrics,

        "Samples": np.nan,
        "Duration (s)": np.nan,
    }

    mean_row = pd.DataFrame(
        [mean_result]
    )

    summary_with_mean = pd.concat(
        [
            summary,
            mean_row,
        ],
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Save CSV summary
    # --------------------------------------------------------

    summary_with_mean.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print("\n")
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(
        summary_with_mean[
            ["Scenario", *METRIC_COLUMNS]
        ].to_string(index=False)
    )

    print(
        f"\nCSV summary saved: {SUMMARY_FILE}"
    )

    # --------------------------------------------------------
    # Mean metrics SVG
    # --------------------------------------------------------

    mean_svg = (
        METRICS_DIR
        / "mean_metrics.svg"
    )

    save_metrics_svg(
        title="Mean Metrics Across All Scenarios",
        metrics=mean_metrics,
        output_file=mean_svg,
    )

    # --------------------------------------------------------
    # Combined metrics SVG
    # --------------------------------------------------------

    combined_svg = (
        METRICS_DIR
        / "all_scenarios_metrics.svg"
    )

    save_combined_metrics_svg(
        summary_with_mean,
        combined_svg,
    )

    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)

    print(f"Dataset: {DATASET_FILE}")

    print(f"Metrics directory: {METRICS_DIR}")

    print(f"Trajectory plots: {PLOTS_DIR}")

    print(f"Summary CSV: {SUMMARY_FILE}")

    print(f"Mean metrics SVG: {mean_svg}")

    print(f"Combined metrics SVG: {combined_svg}")


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":

    main()