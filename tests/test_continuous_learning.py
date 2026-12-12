"""连续轨迹上的报告时间、策略输入和模型恢复。"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from uav_demo.agent import DQNAgent
from uav_demo.config import EnvConfig, TrainConfig
from uav_demo.direction_prediction import route_examples
from uav_demo.environment import GridWorldEnv
from uav_demo.goal_inference import GoalFilterPredictor
from uav_demo.linear_prediction import LinearPredictor
from uav_demo.observation import DEFAULT_OBSERVATION_FEATURES, encode_observation, feature_slice
from uav_demo.ppo import PPOAgent
from uav_demo.prediction import forecast_vehicle, report_history
from uav_demo.prediction_data import iter_prediction_routes


class ContinuousLearningTests(unittest.TestCase):
    def test_training_route_matches_delayed_reports_without_truth_features(self):
        config = EnvConfig(motion_model="continuous", observation_delay=3, max_steps=20)
        env = GridWorldEnv(config)
        obs, _ = env.reset(seed=7)
        sample = next(iter_prediction_routes(config, [7]))
        np.testing.assert_allclose(sample["features"][:, :2], env.car_trajectory / (config.grid_size - 1),
                                   atol=1e-7)
        self.assertIsNone(forecast_vehicle(LinearPredictor(), obs, config, (1,)))
        for _ in range(6):
            obs, *_ = env.step(2)
        self.assertEqual(obs["car_history"], report_history(env.car_trajectory, 6, 3))
        self.assertNotIn("true_car_trajectory", obs)
        self.assertNotIn("car_velocity", obs)
        encoded = encode_observation(obs, config)
        self.assertEqual(encoded.size, 20)
        np.testing.assert_allclose(encoded[-2:], np.asarray(obs["uav_velocity"]) / config.uav_max_speed)
        np.testing.assert_allclose(encoded[2], obs["uav_speed"] / config.uav_max_speed)

    def test_recent_stop_and_velocity_scale_use_only_reported_motion(self):
        config = EnvConfig(motion_model="continuous", meters_per_cell=2., decision_dt=.25, car_speed=4.)
        obs, _ = GridWorldEnv(config).reset(seed=5)
        obs.update(time=5, observation_age=3, car_pos=(3.75, 2.25),
                   car_history=((0, (3.25, 2.25)), (2, (3.75, 2.25))))
        np.testing.assert_allclose(encode_observation(obs, config, ("car_velocity",)), (.5, 0))
        np.testing.assert_allclose(forecast_vehicle(LinearPredictor(), obs, config, (0, 2)),
                                   [[4.5, 2.25], [5., 2.25]])
        obs.update(time=6, car_history=(*obs["car_history"], (3, obs["car_pos"])))
        np.testing.assert_allclose(forecast_vehicle(LinearPredictor(), obs, config, (2,)), [[3.75, 2.25]])

    def test_discrete_labels_are_rejected_before_fitting(self):
        config = EnvConfig(motion_model="continuous", car_route="random")
        with self.assertRaisesRegex(ValueError, "连续"):
            route_examples(config, [1])
        with self.assertRaisesRegex(ValueError, "连续"):
            GoalFilterPredictor.fit(config, {"train": [1]})

    def test_separate_rule_prior_keeps_velocity_and_marks_oracle_use(self):
        cfg = EnvConfig(motion_model="continuous")
        env = GridWorldEnv(cfg, expose_truth=True)
        obs, _ = env.reset(9)
        train = TrainConfig(rule_source="oracle", rule_prior=.5, rule_action_input=False,
                            use_motion_prediction=False, hidden_sizes=(8,))
        agent = DQNAgent(encode_observation(obs, cfg).size, env.action_count, train, env_config=cfg)
        self.assertTrue(agent.config.network_uses_true_future)
        self.assertEqual(agent.network_input_size, 20)
        mask = env.valid_action_mask()
        self.assertTrue(mask[agent.choose_action(obs, mask=mask)])

    def test_continuous_checkpoint_keeps_velocity_features_and_motion_semantics(self):
        cfg = EnvConfig(motion_model="continuous", max_steps=20, uav_max_speed=7.)
        env = GridWorldEnv(cfg)
        env.reset(seed=22)
        obs, *_ = env.step(1)
        names = DEFAULT_OBSERVATION_FEATURES + ("rule_action",)
        size = encode_observation(obs, cfg, names).size
        for cls, old_version in ((DQNAgent, 9), (PPOAgent, 2)):
            with self.subTest(agent=cls.__name__), tempfile.TemporaryDirectory() as folder:
                train = TrainConfig(observation_features=names, hidden_sizes=(8,), prediction_model_type="linear")
                agent = cls(size, env.action_count, train, LinearPredictor(), env_config=cfg)
                path = Path(folder) / "policy.pt"
                agent.save(path, cfg)
                loaded, restored = cls.load(path)
                self.assertEqual(restored, cfg)
                velocity = feature_slice(loaded.config.observation_features, "uav_velocity")
                np.testing.assert_allclose(loaded._features(obs)[velocity], np.asarray(obs["uav_velocity"]) / 7.)
                np.testing.assert_array_equal(agent._features(obs), loaded._features(obs))
                saved = torch.load(path, weights_only=True)
                saved["format_version"] = old_version
                torch.save(saved, path)
                with self.assertRaisesRegex(ValueError, "运动模型"):
                    cls.load(path)
