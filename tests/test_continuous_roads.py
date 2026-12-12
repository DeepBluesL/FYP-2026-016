"""连续道路车辆的路线、目的地和路口运动。"""

import unittest
from dataclasses import replace

import numpy as np

from uav_demo.car_dynamics import generate_continuous_route
from uav_demo.config import EnvConfig
from uav_demo.roads import ROAD_WIDTH_M, road_axes
from uav_demo.vehicle import generate_vehicle_trajectory


class ContinuousRoadTests(unittest.TestCase):
    def setUp(self):
        self.cfg = EnvConfig(motion_model="continuous", car_route="roads")
        self.side = (self.cfg.grid_size - 1) * self.cfg.meters_per_cell
        self.axes = np.asarray(road_axes(self.side))

    def test_route_and_destinations_match_predictor_sampling(self):
        cfg = self.cfg
        p, first, goals, _ = generate_continuous_route(cfg, np.random.default_rng(4))
        route, goal, samples = generate_vehicle_trajectory(cfg, np.random.default_rng(4), with_goals=True)
        self.assertEqual(first, goal)
        np.testing.assert_array_equal(p[::cfg.physics_substeps], route)
        np.testing.assert_array_equal(goals[::cfg.physics_substeps], samples)
        other, other_goal = generate_vehicle_trajectory(cfg, np.random.default_rng(7))
        self.assertFalse(np.array_equal(route, other))
        self.assertNotEqual(first, other_goal)

    def test_intersections_allow_both_turns_and_through_traffic_without_u_turns(self):
        cfg = self.cfg
        turns = set()
        for seed in range(8):
            p, _, goals, speed = generate_continuous_route(cfg, np.random.default_rng(seed))
            p *= cfg.meters_per_cell
            goals *= cfg.meters_per_cell
            self.assertTrue(np.all((p >= 0) & (p <= self.side)))
            deviation = np.abs(p[:, :, None] - self.axes).min(axis=(1, 2))
            self.assertLessEqual(deviation.max(), ROAD_WIDTH_M / 2)
            # 起点、目的地都在路网内。切弯时后轴从路口中心附近驶过，车速始终为正。
            changed = np.flatnonzero(np.any(np.diff(goals, axis=0), axis=1))
            self.assertGreaterEqual(len(changed), 2)
            self.assertTrue(np.all(np.isin(goals, self.axes)))
            self.assertTrue(np.all(np.linalg.norm(p[changed] - goals[changed], axis=1) < ROAD_WIDTH_M / 2))
            self.assertTrue(np.all(speed[1:] > 0))
            # 根据最近路口的变化确定车辆经过每条道路时的方向。
            nearest = np.abs(p[:, :, None] - self.axes).argmin(axis=2)
            hops = np.diff(nearest, axis=0)
            hops = hops[np.any(hops, axis=1)]
            self.assertTrue(np.all(np.abs(hops).sum(axis=1) == 1))
            for (x, y), (u, v) in zip(hops, hops[1:]):
                self.assertGreaterEqual(x * u + y * v, 0)
                turns.add(x * v - y * u)
        self.assertEqual(turns, {-1, 0, 1})

    def test_turn_speed_and_controls_are_limited(self):
        cfg = self.cfg
        trace = []
        p, _, _, speed = generate_continuous_route(cfg, np.random.default_rng(7), steering_trace=trace)
        dt = cfg.decision_dt / cfg.physics_substeps
        acceleration = np.diff(speed) / dt
        self.assertLessEqual(acceleration.max(), cfg.car_accel + 1e-9)
        self.assertGreaterEqual(acceleration.min(), -cfg.car_brake - 1e-9)
        self.assertLessEqual(speed.max(), cfg.car_speed)
        self.assertLessEqual(np.linalg.norm(np.diff(p, axis=0), axis=1).max() * cfg.meters_per_cell,
                             cfg.car_speed * dt + 1e-9)
        angle = np.asarray(trace)[:, 1]
        self.assertLessEqual(np.abs(angle).max(), cfg.max_steer_deg)
        self.assertLessEqual(np.abs(np.diff(angle)).max(), cfg.steer_rate_deg * cfg.decision_dt + 1e-9)
        turning = np.abs(angle) > 15.
        self.assertTrue(turning.any())
        self.assertLess(speed[::cfg.physics_substeps][turning].max(), cfg.car_speed)

    def test_impossible_bend_is_rejected(self):
        cfg = replace(self.cfg, wheelbase=12.)
        with self.assertRaisesRegex(ValueError, "转弯半径"):
            generate_continuous_route(cfg, np.random.default_rng(1))
