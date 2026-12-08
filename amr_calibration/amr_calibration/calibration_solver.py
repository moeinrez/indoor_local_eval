#!/usr/bin/env python3

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


# [left wheel radius, right wheel radius, wheel separation]
INITIAL_PARAMETERS = np.array([0.1, 0.1, 0.505])

# Optimization bounds:
LOWER_BOUNDS = np.array([0.05, 0.05, 0.25])
UPPER_BOUNDS = np.array([0.15, 0.15, 0.70])

YAW_SCALE = 0.23

def load_dataset(csv_path):
    """Load and organize calibration data by scenario."""

    required_columns = [
        'scenario_id',
        'relative_time',
        'left_position',
        'right_position',
        'gt_x',
        'gt_y',
        'gt_yaw',
    ]

    scenarios = {}

    with open(csv_path, 'r', newline='') as file:
        reader = csv.DictReader(file)

        missing = [
            column for column in required_columns
            if column not in (reader.fieldnames or [])
        ]

        if missing:
            raise ValueError(
                f"Missing CSV columns: {missing}"
            )

        for row in reader:
            scenario_id = int(row['scenario_id'])

            sample = {
                'time': float(row['relative_time']),
                'left': float(row['left_position']),
                'right': float(row['right_position']),
                'x': float(row['gt_x']),
                'y': float(row['gt_y']),
                'yaw': float(row['gt_yaw']),
            }

            if not all(np.isfinite(list(sample.values()))):
                continue

            scenarios.setdefault(scenario_id, []).append(sample)

    if not scenarios:
        raise ValueError("No valid calibration data found.")

    # Sort samples chronologically.
    for scenario_id in scenarios:
        scenarios[scenario_id].sort(
            key=lambda sample: sample['time']
        )

        if len(scenarios[scenario_id]) < 2:
            raise ValueError(
                f"Scenario {scenario_id} has fewer than two samples."
            )

    return scenarios


def predict_trajectory(left_positions, right_positions, parameters):
    """
    Predict robot trajectory using differential-drive kinematics.

    Parameters:
        left_positions: Left wheel encoder positions [rad]
        right_positions: Right wheel encoder positions [rad]
        parameters: [r_left, r_right, wheel_separation]

    Returns:
        Predicted x, y, yaw arrays.
    """

    r_left, r_right, wheel_separation = parameters

    number_of_samples = len(left_positions)

    x = np.zeros(number_of_samples)
    y = np.zeros(number_of_samples)
    yaw = np.zeros(number_of_samples)

    for i in range(1, number_of_samples):

        # Wheel angular displacement.
        delta_phi_left = (
            left_positions[i] - left_positions[i - 1]
        )

        delta_phi_right = (
            right_positions[i] - right_positions[i - 1]
        )

        # Wheel linear displacement.
        delta_left = r_left * delta_phi_left
        delta_right = r_right * delta_phi_right

        # Robot linear and angular displacement.
        delta_s = (delta_right + delta_left) / 2.0

        delta_yaw = (
            delta_right - delta_left
        ) / wheel_separation

        # Exact integration for constant curvature.
        half_delta_yaw = delta_yaw / 2.0

        if abs(half_delta_yaw) < 1e-9:
            sinc_value = 1.0
        else:
            sinc_value = (
                math.sin(half_delta_yaw) / half_delta_yaw
            )

        distance = delta_s * sinc_value

        middle_yaw = yaw[i - 1] + half_delta_yaw

        x[i] = (
            x[i - 1]
            + distance * math.cos(middle_yaw)
        )

        y[i] = (
            y[i - 1]
            + distance * math.sin(middle_yaw)
        )

        yaw[i] = yaw[i - 1] + delta_yaw

    return x, y, yaw


def calculate_residuals(parameters, scenarios):
    """Calculate trajectory errors for all experiments."""

    residuals = []

    for scenario_id, samples in scenarios.items():

        left_positions = np.array([
            sample['left'] for sample in samples
        ])

        right_positions = np.array([
            sample['right'] for sample in samples
        ])

        gt_x = np.array([
            sample['x'] for sample in samples
        ])

        gt_y = np.array([
            sample['y'] for sample in samples
        ])

        gt_yaw = np.array([
            sample['yaw'] for sample in samples
        ])

        predicted_x, predicted_y, predicted_yaw = (
            predict_trajectory(
                left_positions,
                right_positions,
                parameters
            )
        )

        error_x = predicted_x - gt_x
        error_y = predicted_y - gt_y
        error_yaw = predicted_yaw - gt_yaw

        # Combine position and orientation errors.
        scenario_residuals = np.column_stack([
            error_x,
            error_y,
            error_yaw * YAW_SCALE
        ])

        residuals.append(scenario_residuals.ravel())

    return np.concatenate(residuals)


def calculate_metrics(parameters, scenarios):
    """Calculate trajectory accuracy for each scenario."""

    results = {}

    for scenario_id, samples in scenarios.items():

        left_positions = np.array([
            sample['left'] for sample in samples
        ])

        right_positions = np.array([
            sample['right'] for sample in samples
        ])

        gt_x = np.array([
            sample['x'] for sample in samples
        ])

        gt_y = np.array([
            sample['y'] for sample in samples
        ])

        gt_yaw = np.array([
            sample['yaw'] for sample in samples
        ])

        predicted_x, predicted_y, predicted_yaw = (
            predict_trajectory(
                left_positions,
                right_positions,
                parameters
            )
        )

        position_error = np.sqrt(
            (predicted_x - gt_x) ** 2
            + (predicted_y - gt_y) ** 2
        )

        yaw_error = predicted_yaw - gt_yaw

        results[scenario_id] = {
            'position_rmse': np.sqrt(
                np.mean(position_error ** 2)
            ),
            'final_position_error': position_error[-1],
            'yaw_rmse_deg': np.degrees(
                np.sqrt(np.mean(yaw_error ** 2))
            ),
            'final_yaw_error_deg': np.degrees(
                yaw_error[-1]
            ),
        }

    return results


def print_metrics(title, metrics):

    print(f"\n{title}")
    print("-" * 88)

    print(
        f"{'Scenario':<12}"
        f"{'Position RMSE':>17}"
        f"{'Final Pos. Err.':>19}"
        f"{'Yaw RMSE':>17}"
        f"{'Final Yaw Err.':>19}"
    )

    print("-" * 88)

    for scenario_id, values in metrics.items():

        print(
            f"{scenario_id:<12}"
            f"{values['position_rmse']:>14.5f} m"
            f"{values['final_position_error']:>16.5f} m"
            f"{values['yaw_rmse_deg']:>14.5f} deg"
            f"{values['final_yaw_error_deg']:>16.5f} deg"
        )


def save_parameters(output_path, parameters, result):

    r_left, r_right, separation = parameters

    with open(output_path, 'w') as file:

        file.write("# Differential-drive calibration results\n")
        file.write("# Estimated using nonlinear least squares\n\n")

        file.write("wheel_parameters:\n")
        file.write(f"  left_wheel_radius: {r_left:.8f}\n")
        file.write(f"  right_wheel_radius: {r_right:.8f}\n")
        file.write(f"  wheel_separation: {separation:.8f}\n\n")

        file.write("initial_parameters:\n")
        file.write(
            f"  left_wheel_radius: {INITIAL_PARAMETERS[0]:.8f}\n"
        )
        file.write(
            f"  right_wheel_radius: {INITIAL_PARAMETERS[1]:.8f}\n"
        )
        file.write(
            f"  wheel_separation: {INITIAL_PARAMETERS[2]:.8f}\n\n"
        )

        file.write("optimization:\n")
        file.write(f"  success: {result.success}\n")
        file.write(f"  cost: {result.cost:.10f}\n")
        file.write(f"  optimality: {result.optimality:.10f}\n")


def main():

    parser = argparse.ArgumentParser(
        description="Differential-drive robot calibration solver"
    )

    parser.add_argument(
        '--input',
        default='~/amr_ws/calibration_data.csv',
        help='Input calibration CSV file'
    )

    parser.add_argument(
        '--output',
        default='~/amr_ws/calibrated_parameters.yaml',
        help='Output parameter YAML file'
    )

    args = parser.parse_args()

    csv_path = Path(args.input).expanduser()
    output_path = Path(args.output).expanduser()

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Calibration dataset not found: {csv_path}"
        )

    print("\nLoading calibration dataset...")

    scenarios = load_dataset(csv_path)

    total_samples = sum(
        len(samples) for samples in scenarios.values()
    )

    print(f"Dataset: {csv_path}")
    print(f"Number of scenarios: {len(scenarios)}")
    print(f"Total samples: {total_samples}")

    for scenario_id, samples in scenarios.items():
        print(
            f"  Scenario {scenario_id}: "
            f"{len(samples)} samples"
        )

    print("\nInitial parameters:")
    print(f"  Left wheel radius:  {INITIAL_PARAMETERS[0]:.6f} m")
    print(f"  Right wheel radius: {INITIAL_PARAMETERS[1]:.6f} m")
    print(f"  Wheel separation:   {INITIAL_PARAMETERS[2]:.6f} m")

    # Evaluate the initial parameters.
    initial_metrics = calculate_metrics(
        INITIAL_PARAMETERS,
        scenarios
    )

    # Nonlinear least-squares optimization.
    print("\nRunning nonlinear least-squares optimization...")

    result = least_squares(
        calculate_residuals,
        INITIAL_PARAMETERS,
        args=(scenarios,),
        bounds=(LOWER_BOUNDS, UPPER_BOUNDS),
        method='trf',
        loss='soft_l1',
        f_scale=0.01,
        x_scale='jac',
        max_nfev=2000,
        verbose=1
    )

    calibrated_parameters = result.x

    r_left, r_right, separation = calibrated_parameters

    print("\n" + "=" * 55)
    print("CALIBRATION RESULTS")
    print("=" * 55)

    print("\nEstimated parameters:")

    print(
        f"  Left wheel radius:  {r_left:.8f} m"
    )

    print(
        f"  Right wheel radius: {r_right:.8f} m"
    )

    print(
        f"  Wheel separation:   {separation:.8f} m"
    )

    print("\nParameter changes:")

    names = [
        "Left wheel radius",
        "Right wheel radius",
        "Wheel separation"
    ]

    for name, initial, calibrated in zip(
        names,
        INITIAL_PARAMETERS,
        calibrated_parameters
    ):

        percentage = (
            (calibrated - initial) / initial
        ) * 100.0

        print(
            f"  {name:<22}: "
            f"{percentage:+.4f}%"
        )

    print(f"\nOptimization successful: {result.success}")
    print(f"Optimization message: {result.message}")
    print(f"Final cost: {result.cost:.10f}")

    # Evaluate calibrated parameters.
    calibrated_metrics = calculate_metrics(
        calibrated_parameters,
        scenarios
    )

    print_metrics(
        "INITIAL PARAMETERS - TRAJECTORY ERRORS",
        initial_metrics
    )

    print_metrics(
        "CALIBRATED PARAMETERS - TRAJECTORY ERRORS",
        calibrated_metrics
    )

    save_parameters(
        output_path,
        calibrated_parameters,
        result
    )

    print("\nCalibration parameters saved to:")
    print(output_path)


if __name__ == '__main__':
    main()