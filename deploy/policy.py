"""仿真平台调用接口：自动加载 DQN 或 PPO，每步输入观测、输出动作编号。

用法：
    policy = Policy(delay=6)                 # 或 Policy("deploy/models/d6.pt")
    builder = ObservationBuilder(policy.config)
    每一步：builder.report(t, car_pos)       # 第 t 步时刻车的位置报告到达（可能是更早时刻的位置）
            obs = builder.build(time, uav_pos, uav_speed, sensing_progress, sensing_complete)
            action = policy.act(obs)        # 0..16，含义见 ACTION_NAMES / ACTIONS
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uav_demo.ppo import PPOAgent
from uav_demo.agent import DQNAgent  # noqa: E402
from uav_demo.environment import ACTION_NAMES, ACTIONS, preview_move  # noqa: E402
from uav_demo.dynamics import continuous_action_mask, preview_uav  # noqa: E402
from uav_demo.planner import minimum_travel_steps  # noqa: E402

MODELS = Path(__file__).resolve().parent / "models"
REQUIRED_KEYS = ("uav_pos", "uav_speed", "uav_goal", "car_pos", "car_history", "time", "sensing_progress",
                 "sensing_complete", "sensing_failed", "observation_age", "has_observation")

__all__ = ["Policy", "ObservationBuilder", "ACTIONS", "ACTION_NAMES"]


class Policy:
    """每步一次 act(observation)；无内部状态，不需要在回合之间 reset。"""

    def __init__(self, model_path: str | Path | None = None, delay: int | None = None):
        if model_path is None:
            if delay is None:
                raise ValueError("model_path 和 delay 至少给一个")
            model_path = MODELS / f"d{delay}.pt"
        metadata = torch.load(model_path, map_location="cpu", weights_only=True)
        agent_type = {"ppo": PPOAgent, "dqn": DQNAgent}[metadata.get("algorithm", "dqn")]
        del metadata
        self.agent, self.config = agent_type.load(model_path)
        if delay is not None and delay != self.config.observation_delay:
            raise ValueError(f"模型按延迟 {self.config.observation_delay} 训练，与 delay={delay} 不一致")

    @property
    def delay(self) -> int:
        return self.config.observation_delay

    def valid_mask(self, observation: dict) -> np.ndarray:
        """与训练环境相同：屏蔽出界动作；采集结束后（auto_return）只保留最短路径返程动作。"""
        observation = _normalized(observation, self.config)
        position, speed = observation["uav_pos"], observation["uav_speed"]
        if self.config.motion_model == "continuous":
            return continuous_action_mask(position, observation["uav_velocity"], self.config,
                                          observation["sensing_complete"] or observation["sensing_failed"])
        grid = self.config.grid_size
        if self.config.auto_return and (observation["sensing_complete"] or observation["sensing_failed"]):
            goal = observation["uav_goal"]
            options = []
            for action in range(len(ACTIONS)):
                target, _, invalid = preview_move(position, speed, action, grid)
                if not invalid:
                    distance = sum(abs(a - b) for a, b in zip(target, goal))
                    options.append((minimum_travel_steps(target, goal), distance, action))
            mask = np.zeros(len(ACTIONS), dtype=bool)
            mask[min(options)[2]] = True
            return mask
        return np.asarray([not preview_move(position, speed, action, grid)[2]
                           for action in range(len(ACTIONS))], dtype=bool)

    def act(self, observation: dict) -> int:
        observation = _normalized(observation, self.config)
        return self.agent.choose_action(observation, epsilon=0.0, mask=self.valid_mask(observation))

    def next_state(self, observation: dict, action: int):
        """预测下一步位置，格点返回速度档，连续模式返回速度向量 (m/s)。"""
        observation = _normalized(observation, self.config)
        if self.config.motion_model == "continuous":
            return preview_uav(observation["uav_pos"], observation["uav_velocity"], action, self.config)[:2]
        position, speed, _ = preview_move(observation["uav_pos"], observation["uav_speed"], action,
                                          self.config.grid_size)
        return tuple(position), speed


class ObservationBuilder:
    """把仿真端收到的延迟车辆报告整理成模型要的观测；每回合新建一个。

    report(t, pos) 记录“第 t 步时刻车的位置”这条报告（仿真端在它到达时调用，t 是位置对应的时刻）。
    只保存已经到达的定位报告，按报告时间排序后提供给策略。
    """

    def __init__(self, config):
        self.config = config
        self.reports: dict[int, tuple[float, float]] = {}
        self.number = float if config.motion_model == "continuous" else int

    def report(self, report_time: int, car_pos) -> None:
        self.reports[int(report_time)] = tuple(map(self.number, car_pos))

    def build(self, time: int, uav_pos, uav_speed: float, sensing_progress: float,
              sensing_complete: bool, sensing_failed: bool = False, *, uav_velocity=None) -> dict:
        history = tuple((t, self.reports[t]) for t in sorted(self.reports) if t <= time)
        latest = history[-1][0] if history else None
        car_pos = history[-1][1] if history else None
        observation = {
            "uav_pos": tuple(map(self.number, uav_pos)), "uav_speed": self.number(uav_speed),
            "uav_goal": tuple(self.config.uav_goal),
            "car_pos": car_pos, "car_history": history, "time": int(time),
            "sensing_progress": self.number(sensing_progress), "sensing_complete": bool(sensing_complete),
            "sensing_failed": bool(sensing_failed),
            "observation_age": time - latest if latest is not None else 0,
            "has_observation": latest is not None,
        }
        if self.config.motion_model == "continuous":
            if uav_velocity is None or len(uav_velocity) != 2:
                raise ValueError("连续模式需要 uav_velocity=(vx, vy)，单位 m/s")
            observation["uav_velocity"] = tuple(map(float, uav_velocity))
            observation["uav_speed"] = math.hypot(*uav_velocity)
        return observation


def _normalized(observation: dict, config) -> dict:
    missing = [key for key in REQUIRED_KEYS if key not in observation]
    if config.motion_model == "continuous" and "uav_velocity" not in observation:
        missing.append("uav_velocity")
    if missing:
        raise KeyError(f"观测缺少字段 {missing}")
    result = dict(observation)
    for key in ("uav_pos", "uav_goal", "car_pos"):
        if result[key] is not None:
            result[key] = tuple(map(float if config.motion_model == "continuous" else int, result[key]))
    return result
