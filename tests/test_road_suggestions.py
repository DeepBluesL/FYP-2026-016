"""道路参数、采集条件和建议动作与网络输入的连接。"""
import argparse
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from uav_demo.agent import DQNAgent
from uav_demo.config import EnvConfig, TrainConfig, add_motion_arguments, motion_kwargs
from uav_demo.environment import GridWorldEnv
from uav_demo.linear_prediction import LinearPredictor
from uav_demo.observation import DEFAULT_OBSERVATION_FEATURES, encode_observation, feature_slice
from uav_demo.ppo import PPOAgent
from uav_demo.predictive_planner import PredictivePlanner


class RoadSuggestionTests(unittest.TestCase):
    def test_road_scale_and_cli_overrides(self):
        parser = argparse.ArgumentParser()
        add_motion_arguments(parser)
        def parse(*options):
            return EnvConfig(**motion_kwargs(parser.parse_args(options)))

        cfg = parse("--car-route", "roads")
        self.assertEqual((cfg.grid_size - 1) * cfg.meters_per_cell, 245.)
        self.assertEqual(cfg.sensing_steps * cfg.decision_dt, 2.)
        self.assertEqual(cfg.sensing_radius * cfg.meters_per_cell, 2.)
        self.assertEqual(cfg.max_steps * cfg.decision_dt, 90.)
        self.assertEqual(parse("--car-route", "roads", "--decision-dt", ".1").sensing_steps, 20)
        self.assertEqual(parse("--car-route", "roads", "--sensing-steps", "15").sensing_steps, 15)
        self.assertEqual(parse("--motion-model", "continuous").meters_per_cell, 1.)
        self.assertEqual(parse().max_steps, 150)
        with self.assertRaises(ValueError):
            parse("--motion-model", "grid", "--car-route", "roads")

    def test_road_collection_requires_two_seconds_and_timeout_fails(self):
        cfg = EnvConfig(car_route="roads", motion_model="continuous", reward_v2=True, max_steps=10)
        env = GridWorldEnv(cfg)
        env.reset(4)
        env.start_measured((10., 10.), (0., 0.), (10., 10.))
        for t in range(10):
            _, _, _, _, info = env.step(0, measurements=[((10., 10.), (0., 0.), (10., 10.))]*10)
            self.assertEqual(info["sensing_complete"], t == 9)
        self.assertEqual(info["sensing_seconds"], 2.)
        env = GridWorldEnv(replace(cfg, max_steps=1, progress_reward=0.))
        env.reset(4)
        _, reward, _, truncated, _ = env.step(0)
        self.assertTrue(truncated)
        self.assertAlmostEqual(reward, cfg.step_penalty + cfg.sensing_failure_penalty)

    def test_suggested_intercept_uses_reports_and_survives_save_load(self):
        cfg = EnvConfig(car_route="roads", motion_model="continuous", observation_delay=3)
        env = GridWorldEnv(cfg)
        obs, _ = env.reset(3000010)
        names = DEFAULT_OBSERVATION_FEATURES + ("rule_action",)
        size = encode_observation(obs, cfg, names).size
        train = TrainConfig(rule_controller="intercept", observation_features=names,
                            prediction_model_type="linear", hidden_sizes=(8,))
        agent = DQNAgent(size, env.action_count, train, LinearPredictor(), env_config=cfg)
        self.assertEqual(agent.rule_action(obs), 0)
        for _ in range(9):
            obs, *_ = env.step(0)
        self.assertNotIn("car_goal", obs)
        self.assertNotIn("true_car_trajectory", obs)
        planner = PredictivePlanner(LinearPredictor(), cfg)
        expected = planner.choose_action(obs, env.valid_action_mask())
        self.assertNotEqual(expected, 0)
        for cls in (DQNAgent, PPOAgent):
            with tempfile.TemporaryDirectory() as folder:
                agent = cls(size, env.action_count, train, LinearPredictor(), env_config=cfg)
                path = Path(folder) / "agent.pt"
                agent.save(path, cfg)
                loaded, restored = cls.load(path)
                self.assertEqual(restored, cfg)
                self.assertEqual(loaded.config.rule_controller, "intercept")
                rule = feature_slice(loaded.config.observation_features, "rule_action")
                np.testing.assert_array_equal(loaded._features(obs)[rule], np.eye(17)[expected])

    def test_intercept_uses_multi_step_predictor_for_separate_prior(self):
        cfg = EnvConfig(car_route="roads", motion_model="continuous")
        env = GridWorldEnv(cfg)
        obs, _ = env.reset(17)
        class Spy(LinearPredictor):
            def predict_positions(self, history, grid_size, steps, move_every=1):
                self.steps = steps
                return super().predict_positions(history, grid_size, steps, move_every)

        predictor = Spy()
        train = TrainConfig(rule_source="predictor", rule_controller="intercept", rule_prior=.5)
        agent = DQNAgent(encode_observation(obs, cfg).size, env.action_count, train, predictor, env_config=cfg)
        agent.choose_action(obs, mask=env.valid_action_mask())
        self.assertIn(30, predictor.steps)
        self.assertEqual(predictor.steps[0], 0)
