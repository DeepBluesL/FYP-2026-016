"""无障碍 GridWorld：采集车辆数据后，从左下角飞到右上角。

使用 reset/step 五返回值约定，不依赖 Gymnasium。
观测返回命名字段，隐藏车辆终点；首次报告到达前不提供车辆位置和方向。
"""

from __future__ import annotations

import math
import numbers

import numpy as np

from .config import EnvConfig
from .dynamics import ACTIONS, contact_interval, continuous_action_mask, preview_uav
from .vehicle import generate_continuous_route, generate_vehicle_trajectory


# 连续模式下 0 为制动，两个速度档均按方向向量归一化。
ACTION_NAMES = ("hover",
                "north_1", "east_1", "south_1", "west_1",
                "north_east_1", "south_east_1", "north_west_1", "south_west_1",
                "north_2", "east_2", "south_2", "west_2",
                "north_east_2", "south_east_2", "north_west_2", "south_west_2")


def preview_move(
        position: tuple[int, int], speed: int, action: int, grid_size: int
) -> tuple[tuple[int, int], int, bool]:
    """无副作用地计算动作；越界则取消整段位移，但仍设置目标速度。"""
    if not isinstance(action, numbers.Integral) or isinstance(action, (bool, np.bool_)):
        raise ValueError(f"action 必须是 0..{len(ACTIONS) - 1} 的整数。")
    if not 0 <= action < len(ACTIONS):
        raise ValueError(f"action 必须是 0..{len(ACTIONS) - 1} 的整数。")

    dx, dy, target_speed = ACTIONS[action]
    new_speed = speed if action == 0 else target_speed
    candidate = (position[0] + dx * new_speed, position[1] + dy * new_speed)
    invalid = not all(0 <= coordinate < grid_size for coordinate in candidate)
    return (position if invalid else candidate), new_speed, invalid


class GridWorldEnv:
    """每步先同时更新双方位置，再判断采集及任务完成。"""

    action_count = len(ACTIONS)

    def __init__(self, config: EnvConfig | None = None, expose_truth: bool = False):
        self.config = config if config is not None else EnvConfig()
        self.continuous = self.config.motion_model == "continuous"
        # 仅真实位置诊断打开：观测里附带完整真实轨迹。默认关闭，观测只含智能体能看到的延迟报告。
        self.expose_truth = expose_truth
        self.uav_pos = tuple(self.config.uav_start)
        self.uav_speed = 0.0 if self.continuous else self.config.initial_speed
        self.uav_velocity = (0., 0.)
        self.car_trajectory = np.empty((self.config.max_steps + 1, 2), dtype=np.int64)
        self.car_goal = (0, 0)
        self.time = 0
        self.sensing_progress = 0
        self.sensing_complete = False
        self.sensing_failed = False
        self.car_velocity = (0, 0)  # 只能从已发生的位移观测方向，初始朝向未知。
        self.car_observation_history = []
        self.travel_distance = 0.0
        self._done = True  # step 前必须先 reset。

    @property
    def sensing_finished(self) -> bool:
        """成功或车辆到站导致失败，都结束采集阶段，后续目标变为 UAV 终点。"""
        return self.sensing_complete or self.sensing_failed

    @property
    def car_pos(self) -> tuple[float, float]:
        """当前车辆位置；未来位置只从 car_trajectory 读取。"""
        point = self.car_trajectory[self.time]
        return tuple(point.tolist())

    @property
    def uav_reached_goal(self):
        if self.continuous:
            return (math.dist(self.uav_pos, self.config.uav_goal) <= self.config.goal_radius
                    and self.uav_speed <= self.config.stop_speed)
        return self.uav_pos == tuple(self.config.uav_goal)

    @property
    def car_arrived(self):
        if self.continuous:
            return (self.config.car_route == "fixed" and self.car_speed <= self.config.stop_speed
                    and math.dist(self.car_pos, self.car_goal) <= self.config.goal_radius)
        return self.car_pos == self.car_goal

    def reset(self, seed: int | None = None) -> tuple[dict, dict]:
        self.measured = False
        #重新生成车辆路线，种子固定时路线不改变
        rng = np.random.default_rng(seed)
        if self.continuous:
            self.car_steering = []
            self.car_path, self.car_goal, self.car_goals, self.car_speeds = generate_continuous_route(
                self.config, rng, steering_trace=self.car_steering)
            self.car_trajectory = self.car_path[::self.config.physics_substeps]
            self.car_speed = float(self.car_speeds[0])
            self.contact_duration = 0.0
            self.uav_velocity = (0., 0.)
        else:
            self.car_trajectory, self.car_goal = generate_vehicle_trajectory(self.config, rng)
        self.uav_pos = tuple(self.config.uav_start)
        self.uav_speed = 0.0 if self.continuous else self.config.initial_speed
        self.time = 0
        self.sensing_progress = 0
        self.sensing_complete = False
        self.sensing_failed = False
        self.car_velocity = (0, 0)
        self.car_observation_history = [(0, self.car_pos)]
        self.travel_distance = 0.0
        self._done = False
        return self._observation(), self._info(invalid_move=False)

    def start_measured(self, uav_position, uav_velocity, car_position):
        """以外部模拟器的首帧替换初值。后续子步必须由同一模拟器提供。"""
        if not self.continuous or self.expose_truth or self._done or self.time != 0:
            raise ValueError("请先 reset 连续环境并关闭真实未来轨迹")
        first = np.asarray((uav_position, uav_velocity, car_position), dtype=float)
        if first.shape != (3, 2) or not np.isfinite(first).all():
            raise ValueError("外部仿真初始位置和速度无效")
        self.uav_pos, self.uav_velocity = map(tuple, first[:2].tolist())
        self.uav_speed = math.hypot(*self.uav_velocity)
        self.car_path[0] = first[2]
        self.car_observation_history = [(0, self.car_pos)]
        self.measured = True
        return self._observation(), self._info(invalid_move=False)

    def valid_action_mask(self) -> np.ndarray:
        """连续模式还预留制动距离，自动返程时只保留控制器选定的动作。"""
        if self.continuous:
            return continuous_action_mask(self.uav_pos, self.uav_velocity, self.config, self.sensing_finished)
        if self.config.auto_return and self.sensing_finished:
            from .planner import minimum_travel_steps  # 延迟导入：planner 依赖本模块
            goal = tuple(self.config.uav_goal)
            options = []
            for action in range(self.action_count):
                position, _, invalid = preview_move(self.uav_pos, self.uav_speed, action, self.config.grid_size)
                if not invalid:
                    distance = sum(abs(a - b) for a, b in zip(position, goal))
                    options.append((minimum_travel_steps(position, goal), distance, action))
            mask = np.zeros(self.action_count, dtype=np.bool_)
            mask[min(options)[2]] = True
            return mask
        return np.asarray([
            not preview_move(self.uav_pos, self.uav_speed, action, self.config.grid_size)[2]
            for action in range(self.action_count)
        ], dtype=np.bool_)

    def _sense_interval(self, uav_path, car_path, speeds):
        """进度以决策周期为单位，可为小数。固定路线在到站子步结束后停止采集。"""
        cfg = self.config
        self.contact_duration = 0.
        eligible = 0.
        for i, (a, b) in enumerate(zip(uav_path, uav_path[1:])):
            start, end = contact_interval(a, b, car_path[i], car_path[i + 1], cfg.sensing_radius)
            self.contact_duration += (end - start) * cfg.decision_dt / cfg.physics_substeps
            if self.sensing_finished:
                continue
            if cfg.sensing_mode == "consecutive" and start > 1e-10:
                self.sensing_progress = 0.
            duration = min((end - start) / cfg.physics_substeps, cfg.sensing_steps - self.sensing_progress)
            eligible += duration
            self.sensing_progress += duration
            if self.sensing_progress >= cfg.sensing_steps - 1e-10:
                self.sensing_progress = cfg.sensing_steps
                self.sensing_complete = True
            elif cfg.sensing_mode == "consecutive" and end < 1 - 1e-10:
                self.sensing_progress = 0.
            if (cfg.car_route == "fixed" and not self.sensing_complete and speeds[i + 1] <= cfg.stop_speed
                    and math.dist(car_path[i + 1], self.car_goal) <= cfg.goal_radius):
                self.sensing_failed = True
        return eligible

    def step(self, action: int, *, measurements=None) -> tuple[dict, float, bool, bool, dict]:
        """外部仿真每次传入各子步末的 (UAV 位置, UAV 速度, 车位)，顺序与仿真时钟一致。"""
        if self._done:
            raise RuntimeError("Please reset first; you cannot continue stepping in a round that has ended.")

        config = self.config
        if self.measured != (measurements is not None):
            raise ValueError("外部实测和本地运动模型不能在同一回合混用")
        old_potential = self._potential() if config.reward_v2 else 0.0
        old_position = self.uav_pos
        finished_before = self.sensing_finished
        # 在同一个任务阶段计算前后距离，避免完成采集时切换目标产生奖励突跳。
        old_target = config.uav_goal if finished_before else self.car_pos
        old_distance = self._distance(old_position, old_target)
        old_car = self.car_pos
        if self.continuous:
            path = [old_position]
            start = self.time * config.physics_substeps
            window = slice(start, start + config.physics_substeps + 1)
            if self.measured:
                samples = np.asarray(measurements, dtype=float)
                if samples.shape != (config.physics_substeps, 3, 2) or not np.isfinite(samples).all():
                    raise ValueError("外部仿真须提供每个物理子步的有效位置和速度")
                path.extend(map(tuple, samples[:, 0].tolist()))
                self.uav_pos = path[-1]
                self.uav_velocity = tuple(samples[-1, 1].tolist())
                self.car_path[window][1:] = samples[:, 2]
                # FastPhysics 的地面车轮分支未同步线速度，改用相邻实测位置。
                delta = np.diff(self.car_path[window], axis=0)
                factor = config.meters_per_cell * config.physics_substeps / config.decision_dt
                self.car_speeds[window][1:] = np.linalg.norm(delta, axis=1) * factor
                invalid = bool(np.any((samples[:, 0] < 0) | (samples[:, 0] > config.grid_size - 1)))
            else:
                self.uav_pos, self.uav_velocity, invalid = preview_uav(
                    old_position, self.uav_velocity, action, config, trace=path)
            self.uav_speed = math.hypot(*self.uav_velocity)
            moved_distance = sum(map(math.dist, path, path[1:]))
            self.car_speed = float(self.car_speeds[window][-1])
            eligible = self._sense_interval(path, self.car_path[window], self.car_speeds[window])
        else:
            self.uav_pos, self.uav_speed, invalid = preview_move(
                old_position, self.uav_speed, action, config.grid_size
            )
            moved_distance = self._distance(old_position, self.uav_pos)
        self.travel_distance += moved_distance
        self.time += 1

        displacement = tuple(b - a for a, b in zip(old_car, self.car_pos))
        if self.continuous:
            self.car_velocity = tuple(d * config.meters_per_cell / config.decision_dt for d in displacement)
        elif any(displacement):
            self.car_velocity = displacement
        self.car_observation_history.append((self.time, self.car_pos))

        new_target = config.uav_goal if finished_before else self.car_pos
        new_distance = self._distance(self.uav_pos, new_target)
        if not finished_before and config.progress_to_contact_boundary:
            old_distance = max(0.0, old_distance - config.sensing_radius)
            new_distance = max(0.0, new_distance - config.sensing_radius)

        # reward计算
        progress_scale = config.failed_return_progress_scale if finished_before and self.sensing_failed else 1.0
        reward = config.step_penalty + config.movement_penalty * moved_distance
        if not config.reward_v2:
            reward += config.progress_reward * progress_scale * (old_distance - new_distance)
            if invalid:
                reward += config.invalid_move_penalty

        # 采集设置，默认半径为 2，使用欧氏距离
        contact = self._distance(self.uav_pos, self.car_pos) <= config.sensing_radius
        if not finished_before and self.continuous:
            if not config.reward_v2:
                reward += config.contact_reward * eligible
            if self.sensing_complete:
                reward += config.sensing_complete_reward
            elif self.sensing_failed:
                reward += config.sensing_failure_penalty
        elif not finished_before:
            if contact:
                self.sensing_progress += 1
                if not config.reward_v2:
                    reward += config.contact_reward
            elif config.sensing_mode == "consecutive":
                self.sensing_progress = 0
            if self.sensing_progress >= config.sensing_steps:
                self.sensing_progress = config.sensing_steps
                self.sensing_complete = True
                reward += config.sensing_complete_reward
            # 到站这一步仍有最后一次采集机会；刚好完成则不处罚。
            # 只有固定路线的车辆会到站停车；随机路线会换新目的地继续行驶，失败只来自超时。
            if (config.car_route == "fixed" and not self.sensing_complete
                    and self.car_pos == self.car_goal):
                self.sensing_failed = True
                reward += config.sensing_failure_penalty

        terminated = bool(self.sensing_finished and self.uav_reached_goal)
        truncated = bool(self.time >= config.max_steps and not terminated)
        if terminated and self.sensing_complete:
            reward += config.success_reward
        elif truncated:
            if config.reward_v2 and config.car_route in ("random", "roads") and not self.sensing_complete:
                reward += config.sensing_failure_penalty  # 随机路线没有到站失败，超时未采完即失败
            else:
                reward += config.timeout_penalty
        self._done = terminated or truncated
        if config.reward_v2:
            new_potential = 0.0 if self._done else self._potential()
            reward += config.shaping_gamma * new_potential - old_potential
        return self._observation(), float(reward), terminated, truncated, self._info(invalid)

    def _potential(self) -> float:
        """reward_v2 的势函数：当前阶段目标的（到感知边界）距离越近、采集进度越高，势越大。"""
        config = self.config
        finished = self.sensing_finished
        distance = self._distance(self.uav_pos, config.uav_goal if finished else self.car_pos)
        if not finished and config.progress_to_contact_boundary:
            distance = max(0.0, distance - config.sensing_radius)
        scale = config.failed_return_progress_scale if self.sensing_failed else 1.0
        return -config.progress_reward * scale * distance + config.contact_reward * self.sensing_progress

    @staticmethod
    def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
        """采集、距离塑形与累计路程均使用欧氏距离；斜向路程含 sqrt(2)。"""
        return float(np.hypot(first[0] - second[0], first[1] - second[1]))

    def _observation(self) -> dict:
        #决定UAV可见车辆哪一刻的位置
        observation_time = self.time - self.config.observation_delay
        has_observation = observation_time >= 0
        history = tuple(self.car_observation_history[:observation_time + 1]) if has_observation else ()
        car_pos = history[-1][1] if history else None
        observation = {
            "uav_pos": tuple(self.uav_pos),
            "uav_speed": self.uav_speed,
            "uav_goal": tuple(self.config.uav_goal),
            "car_pos": car_pos,
            "car_history": history,
            "time": self.time,
            "sensing_progress": self.sensing_progress,
            "sensing_complete": self.sensing_complete,
            "sensing_failed": self.sensing_failed,
            "observation_age": self.time - observation_time if has_observation else 0,
            "has_observation": has_observation,
        }
        if self.continuous:
            observation["uav_velocity"] = self.uav_velocity
        if self.expose_truth:
            observation["true_car_trajectory"] = self.car_trajectory
        return observation

    def _info(self, invalid_move: bool) -> dict:
        contact = self._distance(self.uav_pos, self.car_pos) <= self.config.sensing_radius
        observed = self._observation()
        info = {
            "time": int(self.time),
            "success": bool(self.sensing_complete and self.uav_reached_goal),
            "sensing_complete": bool(self.sensing_complete),
            "sensing_failed": bool(self.sensing_failed),
            "sensing_finished": bool(self.sensing_finished),
            "uav_reached_goal": self.uav_reached_goal,
            "car_arrived": self.car_arrived,
            "phase": "to_goal" if self.sensing_finished else "sensing",
            "sensing_progress": self.sensing_progress,
            "uav_pos": list(self.uav_pos),
            "uav_speed": self.uav_speed,
            "car_pos": list(self.car_pos),
            "car_goal": list(self.car_goal),
            "car_velocity": list(self.car_velocity),
            # 真值仅用于评估/回放；策略使用 observation 中的报告。
            "has_observation": observed["has_observation"],
            "observed_car_pos": list(observed["car_pos"]) if observed["has_observation"] else None,
            "observation_age": observed["observation_age"],
            "travel_distance": float(self.travel_distance),
            "contact": bool(contact),
            "invalid_move": bool(invalid_move),
        }
        if self.continuous:
            if not self.measured:
                info["car_target_steer_deg"], info["car_steer_deg"] = self.car_steering[self.time]
            info.update(uav_velocity=list(self.uav_velocity), car_speed=self.car_speed,
                        elapsed_s=self.time * self.config.decision_dt, contact_duration_s=self.contact_duration,
                        sensing_seconds=self.sensing_progress * self.config.decision_dt,
                        car_goal=self.car_goals[self.time * self.config.physics_substeps].tolist())
        return info
