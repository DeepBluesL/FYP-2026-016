"""格点与连续运动的拦截启发式。只有 OraclePlanner 可读真实未来。"""

import math

import numpy as np

from .dynamics import brake_distance, preview_uav, valid_uav_mask
from .environment import GridWorldEnv, preview_move


def choose_continuous_action(position, velocity, target, mask, config,
                             target_velocity=(0.0, 0.0)) -> int:
    """试飞一个决策周期，再估算消除相对速度时与目标的距离。速度单位为 m/s。"""
    if np.all(mask):  # 规则特征没有来自环境的掩码
        mask = valid_uav_mask(position, velocity, config)

    def score(point, speed, invalid):
        vx, vy = speed[0] - target_velocity[0], speed[1] - target_velocity[1]
        relative_speed = math.hypot(vx, vy)
        coast = brake_distance(relative_speed, config) / relative_speed if relative_speed else 0.0
        dx = (point[0] - target[0]) * config.meters_per_cell + vx * coast
        dy = (point[1] - target[1]) * config.meters_per_cell + vy * coast
        return invalid, math.hypot(dx, dy), relative_speed

    def rollout(point, speed, allowed, depth):
        candidates = []
        for a in np.flatnonzero(allowed):
            state = preview_uav(point, speed, int(a), config)
            outcome = score(*state)
            if depth > 1:
                next_mask = valid_uav_mask(state[0], state[1], config)
                outcome = min(outcome, rollout(state[0], state[1], next_mask, depth - 1)[0])
            candidates.append((outcome, int(a)))
        return min(candidates)

    best, action = rollout(position, velocity, mask, 1)
    if action == 0 and np.count_nonzero(mask) > 1 and tuple(target) == tuple(config.uav_goal):
        # 角落附近，单步最优的刹车可能停在容差外。多试一至两步，允许先调整速度方向。
        for depth in (2, 3):
            if best[1] <= config.goal_radius * config.meters_per_cell or action != 0:
                break
            best, action = rollout(position, velocity, mask, depth)
    return action


def continuous_intercept(position, velocity, forecast, config):
    """按当前速度、加速度和限速估计最早可接触时刻，每次决策重新估计。

    forecast[0] 是当前车位。沿视线方向积分最大加速度可得乐观的可达距离，
    选中的会合点再交给实际动力学预演。接近时跟随车辆速度，避免在车旁急停。
    """
    if len(forecast) < 2:
        raise ValueError("连续拦截需要当前和至少一个未来车位")
    for offset, point in enumerate(forecast[1:], 1):
        dx, dy = point[0] - position[0], point[1] - position[1]
        distance = math.hypot(dx, dy)
        if distance <= config.sensing_radius:
            break
        along = (velocity[0] * dx + velocity[1] * dy) / distance
        duration = offset * config.decision_dt
        accelerating = min(duration, (config.uav_max_speed - along) / config.uav_accel)
        reach = (along + 0.5 * config.uav_accel * accelerating) * accelerating
        reach += config.uav_max_speed * (duration - accelerating)
        if reach >= (distance - config.sensing_radius) * config.meters_per_cell:
            break
    target_velocity = (0.0, 0.0)
    if offset == 1:
        target_velocity = (np.subtract(point, forecast[0]) * config.meters_per_cell / config.decision_dt)
    return tuple(float(v) for v in point), offset, target_velocity


def minimum_travel_steps(start: tuple[int, int], goal: tuple[int, int]) -> int:
    """八方向、网格步长 1/2 时，无障碍下到指定整数格子的最少步数。

    大坐标差为偶数时，若只用最快步数，每步都必须在该轴移动 2；
    另一轴此时只能累计偶数位移，因此小坐标差为奇数时要多一步。
    最短路线可留在起终点包围的矩形内，地图边界不会额外增加步数。
    """
    low, high = sorted(abs(a - b) for a, b in zip(start, goal))
    return (high + 1) // 2 + int(high % 2 == 0 and low % 2 == 1)


class OraclePlanner:
    """预测最早可拦截位置，接近后跟车采集，完成后飞往终点。"""

    def choose_action(self, env: GridWorldEnv) -> int:
        if env.config.motion_model == "continuous":
            target, speed = env.config.uav_goal, (0.0, 0.0)
            if not env.sensing_finished:
                target, _, speed = continuous_intercept(
                    env.uav_pos, env.uav_velocity, env.car_trajectory[env.time:], env.config
                )
            return choose_continuous_action(env.uav_pos, env.uav_velocity, target,
                                            env.valid_action_mask(), env.config, speed)

        candidates = []
        for action in range(env.action_count):
            position, speed, invalid = preview_move(
                env.uav_pos, env.uav_speed, action, env.config.grid_size
            )
            if not invalid:
                candidates.append((action, position, speed))

        if env.sensing_finished:
            target = env.config.uav_goal
        else:
            next_car = env.car_trajectory[min(env.time + 1, env.config.max_steps)]
            # 已能在下一步接触车辆时优先保持接触，避免因重规划打断连续采集。
            contacts = [
                item for item in candidates
                if sum((a - b) ** 2 for a, b in zip(item[1], next_car))
                <= env.config.sensing_radius ** 2
            ]
            if contacts:
                return min(
                    contacts,
                    key=lambda item: (
                        sum((a - b) ** 2 for a, b in zip(item[1], next_car)),
                        item[0] != 0,
                        item[0],
                    ),
                )[0]

            # 直接读取整条已知未来轨迹，选择最早能够赶到的车辆位置。
            target = env.car_trajectory[-1]
            for future_time in range(env.time + 1, env.config.max_steps + 1):
                future_position = env.car_trajectory[future_time]
                if minimum_travel_steps(env.uav_pos, future_position) <= future_time - env.time:
                    target = future_position
                    break

        return min(
            candidates,
            key=lambda item: (
                minimum_travel_steps(item[1], target),
                sum(abs(a - b) for a, b in zip(item[1], target)),
                item[0],
            ),
        )[0]
