"""连续模型的物理约束、边界和感知计时。"""

from dataclasses import replace
import math
import unittest

import numpy as np

from uav_demo.config import EnvConfig
from uav_demo.dynamics import brake_distance, preview_uav, valid_uav_mask
from uav_demo.environment import GridWorldEnv


class ContinuousEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = EnvConfig(motion_model="continuous", uav_start=(15, 15))

    def test_right_angle_reverse_and_braking_are_not_instantaneous(self):
        cfg = self.cfg
        p, v = cfg.uav_start, (8., 0.)
        for action in (9, 12, 0):
            q, w, invalid = preview_uav(p, v, action, cfg)
            self.assertFalse(invalid)
            self.assertLessEqual(math.dist(v, w), cfg.uav_accel * cfg.decision_dt + 1e-10)
            self.assertGreater(w[0], 0.)
            self.assertGreater(q[0], p[0])
            if action == 9:
                self.assertGreater(q[1], p[1])
                self.assertGreater(w[1], 0.)
        q, w = p, v
        for _ in range(60):
            q, w, _ = preview_uav(q, w, 0, cfg)
        self.assertAlmostEqual(q[0] - p[0], brake_distance(8., cfg))
        self.assertLess(math.hypot(*w), 1e-8)

    def test_preview_matches_execution_and_is_stable_when_substeps_double(self):
        cfg = replace(self.cfg, meters_per_cell=1.5)
        env = GridWorldEnv(cfg)
        env.reset(seed=3)
        p, v = cfg.uav_start, (0., 0.)
        for action in [10] * 7 + [9] * 4 + [0] * 9:
            predicted = preview_uav(env.uav_pos, env.uav_velocity, action, cfg)
            obs, _, _, _, info = env.step(action)
            self.assertEqual(predicted, (obs["uav_pos"], obs["uav_velocity"], info["invalid_move"]))
            p, v, _ = preview_uav(p, v, action, replace(cfg, physics_substeps=20))
            np.testing.assert_allclose(p, env.uav_pos, atol=1e-10)
            np.testing.assert_allclose(v, env.uav_velocity, atol=1e-10)
        self.assertGreater(info["travel_distance"], math.dist(cfg.uav_start, env.uav_pos))
        for action in (10, 13):
            _, v, _ = preview_uav(cfg.uav_start, (0., 0.), action, cfg)
            self.assertAlmostEqual(math.hypot(*v), cfg.uav_accel * cfg.decision_dt)

    def test_boundary_mask_leaves_braking_room_and_wall_retains_tangent(self):
        cfg = self.cfg
        self.assertFalse(valid_uav_mask((47., 10.), (4., 0.), cfg)[10])
        self.assertTrue(valid_uav_mask((47., 10.), (4., 0.), cfg)[0])
        point, v, invalid = preview_uav((48.9, 5.), (5., 2.), 10, cfg)
        self.assertTrue(invalid)
        self.assertEqual(point[0], 49)
        self.assertGreater(point[1], 5.)
        self.assertEqual(v[0], 0)
        self.assertGreater(v[1], 0)

    def test_fly_through_between_samples_is_counted_but_consecutive_contact_resets(self):
        for mode in ("cumulative", "consecutive"):
            cfg = replace(self.cfg, physics_substeps=1, sensing_mode=mode, sensing_radius=.5)
            env = GridWorldEnv(cfg)
            env.reset(seed=3)
            env.car_path[:2] = [(14., 15.), (16., 15.)]
            _, _, _, _, info = env.step(0)
            self.assertFalse(info["contact"])
            self.assertAlmostEqual(info["contact_duration_s"], .1)
            self.assertAlmostEqual(info["sensing_progress"], .5 if mode == "cumulative" else 0.)

    def test_reaching_station_ends_eligible_contact_inside_decision(self):
        cfg = replace(self.cfg, physics_substeps=4, sensing_radius=1., sensing_steps=1,
                      progress_reward=0., step_penalty=0.)
        env = GridWorldEnv(cfg)
        env.reset(seed=3)
        env.car_goal = cfg.uav_start
        env.car_path[:5] = cfg.uav_start
        env.car_speeds[:5] = (1., 1., 0., 0., 0.)
        _, reward, _, _, info = env.step(0)
        self.assertTrue(info["sensing_failed"])
        self.assertAlmostEqual(info["sensing_progress"], .5)
        self.assertAlmostEqual(reward, cfg.sensing_failure_penalty + cfg.contact_reward * .5)
        env.reset(seed=3)
        env.car_goal = cfg.uav_start
        env.car_path[:5] = cfg.uav_start
        env.car_speeds[:5] = (1., 1., 1., 1., 0.)
        _, reward, _, _, info = env.step(0)
        self.assertTrue(info["sensing_complete"])
        self.assertFalse(info["sensing_failed"])
        self.assertAlmostEqual(reward, cfg.sensing_complete_reward + cfg.contact_reward)

    def test_goal_requires_low_speed_and_motion_parameters_are_validated(self):
        env = GridWorldEnv(replace(self.cfg, uav_goal=(15.1, 15)))
        env.reset(8)
        env.sensing_complete = True
        self.assertTrue(env.uav_reached_goal)
        _, _, terminated, _, info = env.step(10)
        self.assertFalse(terminated)
        self.assertFalse(info["success"])
        for params in (dict(uav_tau=0), dict(decision_dt=-1), dict(physics_substeps=2.5),
                       dict(meters_per_cell=math.nan), dict(max_steer_deg=90)):
            with self.assertRaises(ValueError):
                replace(self.cfg, **params)
