"""连续模式使用浮点报告、UAV 速度和真实的制动过程。"""

import math
import unittest

import numpy as np

from uav_demo.config import EnvConfig
from uav_demo.environment import GridWorldEnv
from uav_demo.extrapolate_pursuit import ExtrapolatePursuit, predicted_car
from uav_demo.linear_prediction import LinearPredictor
from uav_demo.planner import OraclePlanner, continuous_intercept
from uav_demo.predictive_planner import PredictivePlanner
from uav_demo.simple_pursuit import choose_action


class ContinuousPlannerTests(unittest.TestCase):
    def test_intercept_time_depends_on_velocity_and_keeps_subcell_position(self):
        cfg = EnvConfig(motion_model="continuous")
        forecast = np.tile((31.125, 20.5), (31, 1))
        position = (20, 20.5)
        point, toward, _ = continuous_intercept(position, (8, 0), forecast, cfg)
        _, away, _ = continuous_intercept(position, (-8, 0), forecast, cfg)
        self.assertEqual(point, (31.125, 20.5))
        self.assertLess(toward, away)

    def test_delayed_reports_and_fractional_motion(self):
        cfg = EnvConfig(motion_model="continuous", observation_delay=2)
        env = GridWorldEnv(cfg)
        obs, _ = env.reset(seed=4)
        planner = PredictivePlanner(LinearPredictor(), cfg)
        rule = ExtrapolatePursuit(cfg)
        for _ in range(cfg.observation_delay):
            mask = env.valid_action_mask()
            self.assertEqual(choose_action(obs, cfg, mask), 0)
            self.assertEqual(rule.choose_action(obs, mask), 0)
            self.assertEqual(planner.choose_action(obs, mask), 0)
            self.assertIsNone(planner.last_predictions)
            obs, *_ = env.step(0)
        obs.update(time=5, car_pos=(8.75, 9.5), car_history=((1, (8.25, 9)), (3, (8.75, 9.5))))
        self.assertEqual(predicted_car(obs, cfg), (9.5, 10.25))
        action = planner.choose_action(obs, env.valid_action_mask())
        self.assertTrue(env.valid_action_mask()[action])
        np.testing.assert_allclose(planner.last_predictions[1], (9.5, 10.25))
        self.assertEqual(planner.target, tuple(planner.last_predictions[planner.target_time - 5]))

    def test_braking_and_return_stay_inside_map(self):
        # 离角落约 0.64 格。直接往终点加速会触墙，一直悬停又无法进入 0.6 格容差。
        cfg = EnvConfig(motion_model="continuous", uav_start=(48.55, 48.55), auto_return=True)
        env = GridWorldEnv(cfg)
        env.reset(seed=2)
        env.sensing_complete = True
        actions = []
        for _ in range(cfg.max_steps):
            choices = np.flatnonzero(env.valid_action_mask())
            self.assertEqual(len(choices), 1)
            actions.append(int(choices[0]))
            _, _, terminated, truncated, info = env.step(actions[-1])
            self.assertFalse(info["invalid_move"])
            if terminated or truncated:
                break
        self.assertTrue(info["success"])
        self.assertIn(0, actions)
        self.assertLessEqual(math.dist(env.uav_pos, cfg.uav_goal), cfg.goal_radius)
        self.assertLessEqual(math.hypot(*env.uav_velocity), cfg.stop_speed)

    def test_oracle_can_collect_and_stop(self):
        env = GridWorldEnv(EnvConfig(motion_model="continuous"))
        env.reset(seed=42)
        oracle = OraclePlanner()
        for _ in range(env.config.max_steps):
            action = oracle.choose_action(env)
            self.assertTrue(env.valid_action_mask()[action])
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        self.assertTrue(info["success"])

    def test_random_route_without_hidden_trajectory(self):
        cfg = EnvConfig(motion_model="continuous", car_route="random")
        env = GridWorldEnv(cfg)
        for policy in (ExtrapolatePursuit(cfg).choose_action, PredictivePlanner(LinearPredictor(), cfg).choose_action,
                       lambda obs, mask: choose_action(obs, cfg, mask)):
            obs, _ = env.reset(seed=42)
            for _ in range(cfg.max_steps):
                mask = env.valid_action_mask()
                action = policy(obs, mask)
                self.assertTrue(mask[action])
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            self.assertTrue(info["success"])
