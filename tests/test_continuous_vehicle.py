"""车辆的物理子步、决策采样和边界行为。"""

import math
import unittest
from dataclasses import replace

import numpy as np

from uav_demo.config import EnvConfig
from uav_demo.vehicle import generate_continuous_route, generate_vehicle_trajectory


class ContinuousVehicleTests(unittest.TestCase):
    def test_recorded_steering_respects_servo_rate_and_saturation(self):
        for route in ("fixed", "random"):
            cfg = EnvConfig(motion_model="continuous", car_route=route, steer_rate_deg=15.)
            trace = []
            generate_continuous_route(cfg, np.random.default_rng(7), steering_trace=trace)
            target, actual = np.asarray(trace).T
            self.assertEqual(len(trace), cfg.max_steps + 1)
            self.assertLessEqual(abs(actual).max(), cfg.max_steer_deg)
            self.assertLessEqual(abs(np.diff(actual)).max(), cfg.steer_rate_deg * cfg.decision_dt + 1e-9)
            self.assertGreater(abs(target - actual).max(), .01)

    def test_fixed_route_brakes_and_stays_near_goal(self):
        for size, scale in ((5, 1.0), (25, 1.5), (50, 1.0)):
            cfg = EnvConfig(motion_model="continuous", grid_size=size, uav_goal=(size - 1,) * 2,
                            meters_per_cell=scale)
            for seed in (2, 9, 31):
                with self.subTest(size=size, seed=seed):
                    p, goal, _, v = generate_continuous_route(cfg, np.random.default_rng(seed))
                    self.assertEqual(tuple(p[0]), (size - 1, 0))
                    self.assertEqual(goal, (0, size - 1))
                    self.assertTrue(np.all((p >= 0) & (p <= size - 1)))
                    self.assertEqual(v[0], 0)
                    self.assertGreater(v.max(), 0)
                    self.assertLessEqual(v.max(), cfg.car_speed)
                    dt = cfg.decision_dt / cfg.physics_substeps
                    accel = np.diff(v) / dt
                    self.assertLessEqual(accel.max(), cfg.car_accel + 1e-9)
                    self.assertGreaterEqual(accel.min(), -cfg.car_brake - 1e-9)
                    # 弦长不超过行驶距离，位置从格换算到米再检查。
                    length = np.linalg.norm(np.diff(p, axis=0), axis=1) * scale
                    np.testing.assert_allclose(length, (v[:-1] + v[1:]) * dt / 2, rtol=1e-4)
                    stop = np.flatnonzero(v[1:] == 0)[0] + 1
                    self.assertLess(math.dist(p[stop], goal), cfg.goal_radius)
                    self.assertTrue(np.all(p[stop:] == p[stop]))

    def test_random_goals_change_without_discontinuity(self):
        cfg = EnvConfig(motion_model="continuous", car_route="random")
        p, first, goals, v = generate_continuous_route(cfg, np.random.default_rng(7))
        route, goal, samples = generate_vehicle_trajectory(cfg, np.random.default_rng(7), with_goals=True)
        self.assertEqual(first, goal)
        self.assertEqual(route.shape, (cfg.max_steps + 1, 2))
        np.testing.assert_array_equal(p[::cfg.physics_substeps], route)
        np.testing.assert_array_equal(goals[::cfg.physics_substeps], samples)
        self.assertFalse(np.array_equal(route, generate_vehicle_trajectory(cfg, np.random.default_rng(8))[0]))
        self.assertTrue(8 <= math.dist(route[0], cfg.uav_start) <= 15)
        self.assertTrue(np.all((p >= 0) & (p <= cfg.grid_size - 1)))
        self.assertGreaterEqual(len(np.unique(goals, axis=0)), 5)
        self.assertTrue(np.all(v[1:] > 0))
        delta = np.diff(p, axis=0) * cfg.meters_per_cell
        headings = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
        max_curvature = math.tan(math.radians(cfg.max_steer_deg)) / cfg.wheelbase
        self.assertLessEqual(np.abs(np.diff(headings)).max(),
                             max_curvature * cfg.car_speed * cfg.decision_dt / cfg.physics_substeps)

    def test_halving_substep_preserves_route_and_steering_lag_changes_it(self):
        cfg = EnvConfig(motion_model="continuous")
        for mode in ("fixed", "random"):
            def simulate(**params):
                return generate_vehicle_trajectory(replace(cfg, car_route=mode, **params),
                                                   np.random.default_rng(31))[0]

            base = simulate()
            np.testing.assert_allclose(base, simulate(physics_substeps=20), atol=0.01)
            self.assertGreater(np.max(np.abs(base - simulate(steer_tau=0.3))), 0.01)

    def test_short_horizon_does_not_force_arrival_and_tiny_map_cannot_fit_u_turn(self):
        cfg = EnvConfig(motion_model="continuous", max_steps=3, grid_size=5, uav_goal=(4, 4))
        route, goal = generate_vehicle_trajectory(cfg, np.random.default_rng(3))
        self.assertGreater(math.dist(route[-1], goal), cfg.goal_radius)
        with self.assertRaisesRegex(ValueError, "转弯直径"):
            generate_vehicle_trajectory(replace(cfg, car_route="random"), np.random.default_rng(3))
