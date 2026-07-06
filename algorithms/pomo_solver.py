# -*- coding: utf-8 -*-
"""
POMO Solver: Loads trained model → inference → TruckDroneSolution.

Compatible with week3 experiment runner. Supports MPS acceleration.
"""

import os
import sys
import math
import time
import random
import torch

_pomo_dir = os.path.dirname(os.path.abspath(__file__))
if _pomo_dir not in sys.path:
    sys.path.insert(0, _pomo_dir)

from config import (
    TRUCK_SPEED, DRONE_SPEED, TRUCK_CAPACITY, DRONE_CAPACITY,
    TRUCK_FIXED_COST, TRUCK_DIST_COST_RATE,
    DRONE_DIST_COST_RATE, TARDINESS_COST_RATE,
    DEPOT, BATTERY_CAPACITY,
)
from utils.problem_model import TruckDroneSolution, extract_pareto_front
from algorithms.pomo.pomo_model import POMOModel
from algorithms.pomo.pomo_env import POMOEnv
from algorithms.pomo.pomo_problem import (
    instance_to_pomo_features, insert_drone_missions,
    augment_xy_by_8_fold,
)


class POMOSolver:
    """Uses trained POMO model for EVRP-TW inference."""

    def __init__(self, model_path, device='cpu', use_augmentation=True):
        self.device = torch.device(device)
        self.use_augmentation = use_augmentation
        self._model = None
        self._model_path = model_path

    @property
    def model(self):
        if self._model is None:
            self._model = POMOModel().to(self.device)
            ckpt = torch.load(self._model_path, map_location=self.device, weights_only=False)
            self._model.load_state_dict(ckpt['model_state_dict'])
            self._model.eval()
        return self._model

    def solve(self, instance, n_runs=1, endurance=4.0, seed=42):
        """Solve instance, return list of TruckDroneSolution."""
        random.seed(seed)
        torch.manual_seed(seed)

        all_solutions = []
        for run in range(n_runs):
            sols = self._solve_single(instance, endurance, seed + run)
            all_solutions.extend(sols)
        return all_solutions

    def _solve_single(self, instance, endurance, seed):
        """Single POMO inference run."""
        problem, depot_xy, node_feat = instance_to_pomo_features(instance)
        n = len(instance['customers'])

        # Augmentation
        aug_factor = 8 if self.use_augmentation else 1

        if aug_factor > 1:
            aug_depot, aug_nodes = augment_xy_by_8_fold(
                depot_xy.unsqueeze(0), node_feat.unsqueeze(0))
            aug_depot = aug_depot.to(self.device)
            aug_nodes = aug_nodes.to(self.device)
        else:
            aug_depot = depot_xy.unsqueeze(0).to(self.device)
            aug_nodes = node_feat.unsqueeze(0).to(self.device)

        b_aug = aug_depot.shape[0]
        aug_problems = []
        for i in range(b_aug):
            aug_problems.append({
                'depot_xy': aug_depot[i].cpu(),
                'node_xy': aug_nodes[i, :, :2].cpu(),
                'node_demand': aug_nodes[i, :, 2].cpu(),
                'node_tw_start': aug_nodes[i, :, 3].cpu(),
                'node_tw_end': aug_nodes[i, :, 4].cpu(),
                'node_service': aug_nodes[i, :, 5].cpu(),
            })

        all_routes = self._pomo_inference(aug_problems, instance)

        # Convert to solutions
        solutions = []
        for route in all_routes:
            truck_routes = self._split_routes(route)
            truck_routes, drone_ms = insert_drone_missions(
                truck_routes, instance, drone_endurance=endurance,
                drone_speed=DRONE_SPEED, truck_speed=TRUCK_SPEED,
                drone_capacity=DRONE_CAPACITY)
            solutions.append(TruckDroneSolution(truck_routes, drone_ms, instance))

        return extract_pareto_front(solutions)

    def _pomo_inference(self, problems, instance):
        """Run POMO greedy inference with proper init."""
        env = POMOEnv(
            truck_speed=TRUCK_SPEED, battery_capacity=BATTERY_CAPACITY,
            energy_per_km=1.0, tw_horizon=instance.get('tw_horizon', 240.0))

        with torch.no_grad():
            env.load_problems(problems)
            state = env.reset(device=self.device)

            # Build features on device
            n_prob = len(problems)
            node_feat = torch.zeros(n_prob, env.problem_size, 6, device=self.device)
            depot_xy = torch.zeros(n_prob, 1, 2, device=self.device)
            for i, p in enumerate(problems):
                node_feat[i, :, :2] = p['node_xy'].to(self.device)
                node_feat[i, :, 2] = p['node_demand'].to(self.device)
                node_feat[i, :, 3] = p['node_tw_start'].to(self.device)
                node_feat[i, :, 4] = p['node_tw_end'].to(self.device)
                node_feat[i, :, 5] = p['node_service'].to(self.device)
                depot_xy[i, 0] = p['depot_xy'].to(self.device)

            self.model.pre_forward(depot_xy, node_feat)

            b, pomo = env.batch_size, env.pomo_size

            # Step 0: depot
            env.step(torch.zeros((b, pomo), dtype=torch.long, device=self.device))
            state = env._get_state()

            # Step 1: POMO init
            step1 = torch.arange(1, pomo + 1, dtype=torch.long, device=self.device).unsqueeze(0).expand(b, -1)
            env.step(step1)
            state = env._get_state()

            # Greedy decoding
            done = torch.zeros((b, pomo), dtype=torch.bool, device=self.device)
            for _ in range(pomo * 3):
                if done.all():
                    break
                probs = self.model(state)
                selected = probs.argmax(dim=2)
                step_done = env.step(selected)
                done = done | step_done
                state = env._get_state()

        # Decode routes
        routes = []
        for bi in range(env.batch_size):
            for pi in range(env.pomo_size):
                rlen = env.route_len[bi, pi].item()
                if rlen > 1:
                    routes.append(env.routes[bi, pi, :rlen].cpu().tolist())
        return routes

    def _split_routes(self, flat_route):
        """Split flat route into sub-routes at depot returns."""
        routes, cur = [], []
        for node in flat_route:
            if node == 0:
                if cur:
                    routes.append(cur)
                    cur = []
            else:
                cur.append(node)
        if cur:
            routes.append(cur)
        return routes


def run_pomo(instance, n_runs=1, n_trucks=None, n_drones=None,
             endurance=4.0, seed=42):
    """Interface for experiment runner."""
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'algorithms', 'pomo', 'checkpoints')
    model_path = os.environ.get('POMO_MODEL_PATH',
                                os.path.join(model_dir, 'best_model.pt'))
    if not os.path.exists(model_path):
        model_path = os.path.join(model_dir, 'final_model.pt')
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No POMO model found. Train: python -m algorithms.pomo.train --pretrained")

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    solver = POMOSolver(model_path, device=device, use_augmentation=True)

    all_solutions, times = [], []
    for run in range(n_runs):
        t0 = time.time()
        sols = solver.solve(instance, n_runs=1, endurance=endurance, seed=seed + run)
        times.append(time.time() - t0)
        all_solutions.extend(sols)

    pareto = extract_pareto_front(all_solutions)
    return {
        'solutions': all_solutions,
        'pareto_front': pareto,
        'mean_runtime': sum(times) / max(len(times), 1),
        'std_runtime': (sum((t - sum(times)/len(times))**2 for t in times) / max(len(times)-1, 1))**0.5 if len(times) > 1 else 0,
    }
