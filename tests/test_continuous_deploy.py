"""用可控的 NED 读数验证外部仿真和采集时钟，无需启动 Unreal。"""

import asyncio
import math
import unittest
from unittest.mock import AsyncMock, Mock

from deploy.continuous_airsim import run_mission
from deploy.policy import ObservationBuilder
from uav_demo.config import EnvConfig
from uav_demo.environment import GridWorldEnv


class ContinuousDeployTests(unittest.TestCase):
    def test_outside_measurement_allows_reentry_without_moving_the_recorded_position(self):
        env = GridWorldEnv(EnvConfig(motion_model="continuous"))
        env.reset(1)
        obs, _ = env.start_measured((-.04, -.02), (0., 0.), (12., 4.))
        self.assertEqual(obs["uav_pos"], (-.04, -.02))
        self.assertEqual(env.valid_action_mask().nonzero()[0].tolist(), [5])

    def test_reporting_preserves_fractional_states(self):
        cfg = EnvConfig(motion_model="continuous")
        builder = ObservationBuilder(cfg)
        builder.report(1, (8.1, 9.2))
        state = builder.build(3, (3.3, 4.4), 1., .7, False, uav_velocity=(3., -4.))
        self.assertEqual(state["car_history"], ((1, (8.1, 9.2)),))
        self.assertEqual(state["observation_age"], 2)
        self.assertEqual(state["uav_pos"], (3.3, 4.4))
        self.assertEqual(state["uav_velocity"], (3., -4.))
        self.assertEqual(state["uav_speed"], 5.)
        self.assertEqual(state["sensing_progress"], .7)
        with self.assertRaises(ValueError):
            builder.build(3, (3.3, 4.4), 1., .7, False)

    def test_measured_samples_drive_reward_without_reintegrating_commands(self):
        cfg = EnvConfig(motion_model="continuous", meters_per_cell=2., max_steps=3,
                        observation_delay=1, sensing_steps=2, physics_substeps=2, uav_goal=(1.5, 2.))
        env = GridWorldEnv(cfg)
        env.reset(seed=10)
        policy, world, drone, rover = Mock(), Mock(), Mock(), Mock()
        policy.act.side_effect = [10, 0]
        world.get_sim_time.side_effect = [0, 200_000_000, 200_000_000, 400_000_000]
        clock = 0

        def advance(n):
            nonlocal clock
            clock += n

        def reading():
            return {"pose": {"position": {"x": -96., "y": 12. + clock / 400},
                             "orientation": {"w": 1., "x": 0., "y": 0., "z": 0.}},
                    "twist": {"linear": {"x": 0., "y": 2.5 if clock < 400 else 0.}}}

        async def send(*args, **kwargs):
            return asyncio.create_task(asyncio.sleep(0, result=True))

        world.continue_for_n_steps.side_effect = advance
        drone.get_ground_truth_kinematics.side_effect = reading
        rover.get_ground_truth_kinematics.side_effect = reading
        drone.move_by_velocity_z_async = AsyncMock(side_effect=send)
        rover.set_rover_controls = AsyncMock(side_effect=send)
        records = asyncio.run(run_mission(policy, env, world, drone, rover, (-100., 10.), -8.))
        cmd = drone.move_by_velocity_z_async.await_args_list[0].kwargs
        self.assertEqual((cmd["v_north"], cmd["v_east"], cmd["z"]), (0., 10., -8.))
        self.assertEqual(clock, 400)
        first, second = [call.args[0] for call in policy.act.call_args_list]
        self.assertIsNone(first["car_pos"])
        self.assertEqual(second["car_pos"], (1., 2.))
        self.assertEqual(second["uav_velocity"], (2.5, 0.))
        self.assertEqual(second["uav_pos"], (1.25, 2.))
        self.assertNotIn("true_car_trajectory", second)
        self.assertTrue(records[-1]["success"])
        self.assertAlmostEqual(records[-1]["travel_distance"], .5)
        self.assertAlmostEqual(records[-1]["sensing_seconds"], .4)
        self.assertAlmostEqual(records[-1]["car_speed"], 2.5)

    def test_simulated_only_and_measured_episodes_cannot_be_mixed(self):
        env = GridWorldEnv(EnvConfig(motion_model="continuous"))
        env.reset(1)
        env.start_measured((0., 0.), (0., 0.), (12., 4.))
        with self.assertRaises(ValueError):
            env.step(0)
        with self.assertRaises(ValueError):
            env.step(0, measurements=[((0., 0.), (0., 0.), (math.nan, 4.))] * 10)
        self.assertEqual(env.time, 0)
        env.reset(1)
        env.step(0)
        self.assertEqual(env.time, 1)
