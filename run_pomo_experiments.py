#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
POMO-Only Experiment Runner
============================
Runs POMO on all 48 experiment configurations (same matrix as main.py).
Does NOT re-run P-ACO, NSGA-II, IVND, or No-Drone.

Results are saved in a format compatible with the existing experiment
framework so they can be merged later.

Usage:
    # Step 1: Train POMO model (if not already trained)
    python -m algorithms.pomo.train --epochs 200 --problem-size 50

    # Step 2: Run POMO experiments only
    python run_pomo_experiments.py

    # Or train + run in one go
    python run_pomo_experiments.py --train

    # Quick test mode (1 repeat, small instances)
    python run_pomo_experiments.py --quick
"""

import json
import os
import sys
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure week3 is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from config import (
    RESULTS_DIR, DATA_OUT_DIR,
    RC1_INSTANCES, RC2_INSTANCES,
    CUSTOMER_SIZES, VEHICLE_CONFIGS,
    DRONE_ENDURANCE, N_REPEATS,
    TRUCK_SPEED, DRONE_SPEED, BATTERY_CAPACITY,
    DEPOT,
)
from utils.data_loader import load_instance_from_disk, build_all_instances
from utils.problem_model import (
    evaluate_solution_batch, extract_pareto_front,
    TruckDroneSolution,
)
from algorithms.pomo_solver import POMOSolver


# ── Experiment Matrix (same as main experiment_runner) ──────────────

def build_experiment_matrix():
    """Build the same 48-configuration experiment matrix."""
    matrix = []
    all_source_instances = RC1_INSTANCES + RC2_INSTANCES

    for src_inst in all_source_instances:
        for n_cust in CUSTOMER_SIZES:
            instance_key = f'{src_inst}_{n_cust}c'
            try:
                load_instance_from_disk(instance_key)
            except FileNotFoundError:
                print(f'  WARNING: Instance {instance_key} not found, skipping')
                continue

            vehicle_configs = VEHICLE_CONFIGS[n_cust]

            for n_t, n_d in vehicle_configs:
                for end_name, end_val in DRONE_ENDURANCE.items():
                    tw_type = 'RC1' if src_inst.startswith('RC1') else 'RC2'
                    label = f'{n_cust}c_{tw_type}_{end_name}_{n_t}T+{n_d}D'
                    matrix.append({
                        'instance_key': instance_key,
                        'source_instance': src_inst,
                        'n_customers': n_cust,
                        'tw_type': tw_type,
                        'n_trucks': n_t,
                        'n_drones': n_d,
                        'endurance': end_val,
                        'endurance_name': end_name,
                        'label': label,
                    })

    return matrix


# ── POMO Experiment Runner ──────────────────────────────────────────

def run_pomo_experiment(exp, solver, n_repeats, seed=42):
    """
    Run POMO on a single experiment configuration.

    Args:
        exp: experiment config dict
        solver: POMOSolver instance
        n_repeats: number of independent runs
        seed: base random seed

    Returns:
        dict with experiment results
    """
    instance = load_instance_from_disk(exp['instance_key'])
    n_cust = exp['n_customers']
    endurance = exp['endurance']

    print(f'  Running POMO on {exp["label"]}...')
    t0 = time.time()

    all_solutions = []
    times = []

    for run in range(n_repeats):
        s = seed + run
        t_run = time.time()
        try:
            solutions = solver.solve(instance, n_runs=1, endurance=endurance, seed=s)
            elapsed_run = time.time() - t_run
            times.append(elapsed_run)
            all_solutions.extend(solutions)
        except Exception as e:
            print(f'    WARNING: Run {run+1} failed: {e}')
            continue

    if not all_solutions:
        print(f'    ERROR: All runs failed for {exp["label"]}')
        return None

    elapsed = time.time() - t0
    print(f'    Done in {elapsed:.1f}s ({len(all_solutions)} solutions)')

    # Compute metrics (same format as experiment_runner)
    metrics = evaluate_solution_batch(all_solutions)
    metrics['mean_runtime'] = sum(times) / max(len(times), 1)
    metrics['std_runtime'] = (
        (sum((t - metrics['mean_runtime'])**2 for t in times) / max(len(times)-1, 1))**0.5
        if len(times) > 1 else 0
    )

    return {
        'label': exp['label'],
        'instance_key': exp['instance_key'],
        'source_instance': exp['source_instance'],
        'n_customers': exp['n_customers'],
        'tw_type': exp['tw_type'],
        'n_trucks': exp['n_trucks'],
        'n_drones': exp['n_drones'],
        'endurance': exp['endurance'],
        'endurance_name': exp['endurance_name'],
        'methods': {
            'POMO': {
                'mean_cost': metrics['mean_cost'],
                'std_cost': metrics['std_cost'],
                'mean_tardiness': metrics['mean_tardiness'],
                'std_tardiness': metrics['std_tardiness'],
                'feasibility_rate': metrics['feasibility_rate'],
                'hypervolume': metrics['hypervolume'],
                'pareto_points': metrics.get('pareto_points', []),
                'drone_solution_pct': metrics['drone_solution_pct'],
                'avg_drone_missions': metrics['avg_drone_missions'],
                'pareto_size': metrics['pareto_size'],
                'best_cost': metrics['best_cost'],
                'best_tardiness': metrics['best_tardiness'],
                'mean_runtime': metrics['mean_runtime'],
                'std_runtime': metrics['std_runtime'],
            }
        },
    }


def run_all_pomo_experiments(solver, n_repeats=10, n_workers=4):
    """
    Run POMO on all 48 experiment configurations.

    Args:
        solver: POMOSolver instance
        n_repeats: runs per configuration
        n_workers: parallel workers for inference
    """
    # Build instances
    print('=' * 70)
    print('Building experiment instances...')
    print('=' * 70)
    build_all_instances()

    # Build matrix
    matrix = build_experiment_matrix()
    print(f'\nTotal POMO experiment configurations: {len(matrix)}')
    print(f'Repeats per config: {n_repeats}')
    print(f'Workers: {n_workers}')

    all_results = []
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    for idx, exp in enumerate(matrix):
        print(f'\n{\"=\"*70}')
        print(f'POMO Experiment {idx+1}/{len(matrix)}: {exp[\"label\"]}')
        print(f'  Instance: {exp[\"instance_key\"]} ({exp[\"n_customers\"]} customers, {exp[\"tw_type\"]})')
        print(f'  Config: {exp[\"n_trucks\"]}T+{exp[\"n_drones\"]}D, endurance={exp[\"endurance\"]}km')
        print(f'{\"=\"*70}')

        result = run_pomo_experiment(exp, solver, n_repeats)
        if result:
            all_results.append(result)

        # Save interim results after each experiment
        interim_path = os.path.join(RESULTS_DIR, f'pomo_interim_{timestamp}.json')
        with open(interim_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2)

        print(f'  Progress: {len(all_results)}/{len(matrix)} experiments saved to {interim_path}')

    # Save final results
    final_path = os.path.join(RESULTS_DIR, f'pomo_results_{timestamp}.json')
    with open(final_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

    print(f'\n{\"=\"*70}')
    print(f'All POMO experiments complete!')
    print(f'Results saved to: {final_path}')
    print(f'{\"=\"*70}')

    # Print summary
    print_summary(all_results)

    return all_results, final_path


def print_summary(results):
    """Print a compact results summary."""
    print()
    print(f"{'Label':<45} {'Cost':>10} {'Tardiness':>10} {'HV':>10} {'Feas':>8} {'Drone%':>8} {'Time':>8}")
    print('-' * 95)
    for exp in results:
        m = exp['methods']['POMO']
        label = exp['label'][:44]
        print(f'{label:<45} {m[\"mean_cost\"]:>10.1f} {m[\"mean_tardiness\"]:>10.1f} '
              f'{m[\"hypervolume\"]:>10.0f} {m[\"feasibility_rate\"]*100:>7.0f}% '
              f'{m[\"drone_solution_pct\"]:>7.1f}% {m[\"mean_runtime\"]:>7.1f}s')


# ── Model Training ──────────────────────────────────────────────────

def train_pomo_model(epochs=80, problem_size=50, batch_size=64, device='cpu', pretrained=True):
    """Train POMO model before experiments."""
    print('=' * 70)
    print('Training POMO Model')
    print('=' * 70)

    from algorithms.pomo.pomo_model import POMOModel
    from algorithms.pomo.pomo_trainer import POMOTrainer

    model = POMOModel()

    # Transfer learning
    if pretrained:
        cvrp_path = os.path.join(os.path.dirname(__file__), '..',
                                 'POMO', 'NEW_py_ver', 'CVRP', 'POMO',
                                 'result', 'saved_CVRP100_model', 'checkpoint-30500.pt')
        if os.path.exists(cvrp_path):
            print(f'Loading CVRP pre-trained weights...')
            model.load_cvrp_pretrained(cvrp_path)

    trainer = POMOTrainer(
        model=model,
        problem_size=problem_size,
        batch_size=batch_size,
        lr=1e-4,
        weight_decay=1e-6,
        device=device,
        checkpoint_dir=os.path.join(os.path.dirname(__file__),
                                    'algorithms', 'pomo', 'checkpoints'),
        truck_speed=TRUCK_SPEED,
        battery_capacity=BATTERY_CAPACITY,
        energy_per_km=1.0,
        tw_horizon=240.0,
    )

    history = trainer.run(
        epochs=epochs,
        episodes_per_epoch=400,
        tw_type='mixed',
        lr_milestones=[int(epochs * 0.75), int(epochs * 0.95)],
        gamma=0.1,
        save_interval=max(epochs // 10, 10),
    )

    return trainer


# ── Main ────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description='POMO-Only Experiments')
    parser.add_argument('--train', action='store_true',
                        help='Train POMO model before running experiments')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Training epochs (if --train)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick test: 1 repeat, 25c only, minimal training')
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to trained model checkpoint')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of parallel workers')
    parser.add_argument('--repeats', type=int, default=None,
                        help='Runs per config (default: from config.N_REPEATS)')
    args = parser.parse_args()

    # Determine device
    device = args.device
    if device == 'mps' and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU")
        device = 'cpu'

    # Set torch threads
    if device == 'cpu':
        import multiprocessing
        torch.set_num_threads(min(multiprocessing.cpu_count(), 8))
        print(f"Torch threads: {min(multiprocessing.cpu_count(), 8)}")

    # Quick mode
    if args.quick:
        import config
        config.N_REPEATS = 1
        config.CUSTOMER_SIZES = [25]
        n_repeats = 1
        if args.epochs == 200:
            args.epochs = 20  # minimal training for quick test
        print('QUICK TEST MODE')
    else:
        n_repeats = args.repeats if args.repeats is not None else N_REPEATS

    # Train model if requested
    model_path = args.model_path
    if args.train or model_path is None:
        trainer = train_pomo_model(
            epochs=args.epochs,
            problem_size=50,
            batch_size=64,
            device=device,
        )
        model_path = os.path.join(
            os.path.dirname(__file__),
            'algorithms', 'pomo', 'checkpoints', 'best_model.pt'
        )

    # Find model path
    if model_path is None:
        default_path = os.path.join(
            os.path.dirname(__file__),
            'algorithms', 'pomo', 'checkpoints', 'best_model.pt'
        )
        if os.path.exists(default_path):
            model_path = default_path
        else:
            final_path = os.path.join(
                os.path.dirname(__file__),
                'algorithms', 'pomo', 'checkpoints', 'final_model.pt'
            )
            if os.path.exists(final_path):
                model_path = final_path
            else:
                print("No trained model found. Use --train to train first.")
                print("Or specify --model-path to a checkpoint.")
                sys.exit(1)

    print(f'\nLoading POMO model from: {model_path}')
    solver = POMOSolver(model_path, device=device, use_augmentation=True)

    # Run experiments
    results, path = run_all_pomo_experiments(
        solver, n_repeats=n_repeats, n_workers=args.workers
    )

    print(f'\nPOMO experiments complete!')
    print(f'Results: {path}')
    print(f'\nTo merge with existing results, use:')
    print(f'  python merge_results.py')


if __name__ == '__main__':
    main()
