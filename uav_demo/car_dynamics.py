"""连续车辆轨迹。内部采用米、秒、弧度，位置以车辆后轴中心为准。"""

from __future__ import annotations

from math import atan2, ceil, cos, degrees, exp, hypot, pi, radians, sin, sqrt, tan

import numpy as np

from .config import EnvConfig
from .roads import ROAD_WIDTH_M, road_axes, road_guide


def _fixed_guide(side, radius, lookahead, rng):
    # 在起终点连线的法向上扰动三次 Bézier 曲线的两个控制点。
    # 沿对角线的投影仍与参数 t 成正比，车辆可用实际位置找前视点。
    offset = 0.27 * side * min(1.0, side / (6 * max(radius, lookahead)))
    a, b = rng.uniform(-offset, offset, 2).tolist()

    def target(x, y):
        t = min(1.0, ((side - x + y) / 2 + lookahead / sqrt(2)) / side)
        shift = 3 * t * (1 - t) * ((1 - t) * a + t * b)
        return side * (1 - t) + shift, side * t + shift, (0.0, side)

    return side, 0.0, atan2(side + 3 * a, -side + 3 * a), 0.0, target


def _random_guide(config, side, radius, lookahead, rng):
    # 依次经过地图中心周围的四个象限。每经过一个航点就随机选下一个半径，
    # 相邻航点间平滑改变半径，转弯空间不足时减少扰动。
    if 2 * radius >= side:
        raise ValueError("连续 random 路线要求地图边长大于最小转弯直径，请增大地图或 meters_per_cell")
    center = side / 2
    span = min(0.18 * side, (center - radius) * 0.35)
    # 圆心相对地图中心向起点方向偏移，预留外侧转向余量。
    ux, uy = config.uav_start
    ux, uy = ux * config.meters_per_cell, uy * config.meters_per_cell
    cx = center + rng.uniform(-0.18, 0.075) * span * (1 if ux < center else -1)
    cy = center + rng.uniform(-0.18, 0.075) * span * (1 if uy < center else -1)
    angle = atan2(uy - cy, ux - cx)
    angle += rng.uniform(-0.15, 0.15)
    direction = int(rng.choice((-1, 1)))
    r0 = center - rng.uniform(0.25, 0.4) * span
    r1, r2 = (center - rng.uniform(0.35, 1.3, 2) * span).tolist()

    def point(theta, r):
        return cx + r * cos(theta), cy + r * sin(theta)

    def target(x, y):
        nonlocal angle, r0, r1, r2
        phase = (direction * (atan2(y - cy, x - cx) - angle) + pi) % (2 * pi) - pi
        if phase >= pi / 2:
            angle += direction * pi / 2
            phase -= pi / 2
            r0, r1, r2 = r1, r2, center - rng.uniform(0.35, 1.3) * span
        ahead = phase + lookahead / r0
        t = ahead / (pi / 2)
        start, end = r0, r1
        if t > 1:
            start, end, t = r1, r2, t - 1
        r = start + (end - start) * t * t * (3 - 2 * t)
        return *point(angle + direction * ahead, r), point(angle + direction * pi / 2, r1)

    return (*point(angle, r0), angle + direction * pi / 2,
            direction * atan2(config.wheelbase, r0), target)


def generate_continuous_route(config: EnvConfig, rng: np.random.Generator, *, steering_trace=None) -> tuple:
    """返回每个子步的位置、首个目标、各子步目标和速度。可选记录每次决策时的目标与实际转角（度）。"""
    scale = config.meters_per_cell
    side = (config.grid_size - 1) * scale
    dt = config.decision_dt / config.physics_substeps
    max_steer = radians(config.max_steer_deg)
    steer_step = radians(config.steer_rate_deg) * dt
    response = 1 - exp(-dt / config.steer_tau)
    min_radius = config.wheelbase / tan(max_steer)
    # 在小地图或慢转向机构上降速，给舵机留出至少两个响应周期的前视距离。
    steer_time = max(2 * dt, config.steer_tau, 0.25 * config.max_steer_deg / config.steer_rate_deg)
    lookahead = min(0.35 * side, max(1.0, config.car_speed * max(0.75, 2 * steer_time)))
    speed_limit = min(config.car_speed, lookahead / (2 * steer_time))
    fixed = config.car_route == "fixed"
    roads = config.car_route == "roads"
    if roads:
        x, y, heading, steer, target = road_guide(config, side, min_radius, lookahead, steer_time, rng)
    elif fixed:
        x, y, heading, steer, target = _fixed_guide(side, min_radius, lookahead, rng)
    else:
        x, y, heading, steer, target = _random_guide(config, side, min_radius, lookahead, rng)

    speeds = np.empty(config.max_steps * config.physics_substeps + 1)
    positions = np.empty((len(speeds), 2))
    goals = np.empty_like(positions)
    speed = 0.0
    desired = steer
    for i in range(len(speeds)):
        if steering_trace is not None and i % config.physics_substeps == 0:
            steering_trace.append((degrees(desired), degrees(steer)))
        if roads:
            tx, ty, goal, cruise = target(x, y)
        else:
            tx, ty, goal = target(x, y)
            cruise = speed_limit
        positions[i], goals[i], speeds[i] = (x, y), goal, speed
        if fixed:
            distance = hypot(x, side - y)
            if distance <= config.goal_radius * scale and speed == 0:
                positions[i:], goals[i:], speeds[i:] = (x, y), goal, 0
                if steering_trace is not None:
                    remaining_frames = config.max_steps + 1 - len(steering_trace)
                    steering_trace.extend([(degrees(steer), degrees(steer))] * remaining_frames)
                break
            # 扣除本步开始时的半步位移。若余下 n 步制动到零，
            # 梯形积分还需 dt * (n * v_next - n * (n - 1) * brake * dt / 2)。
            remaining = max(0.0, distance - 0.25 * config.goal_radius * scale - speed * dt / 2)
            n = max(1, ceil(sqrt(0.25 + 2 * remaining / (config.car_brake * dt**2)) - 0.5))
            stopping_speed = remaining / (n * dt) + (n - 1) * config.car_brake * dt / 2
            cruise = min(cruise, stopping_speed, distance / (2 * steer_time))
            if distance <= 0.5 * config.goal_radius * scale:
                cruise = 0.0
        new_speed = max(speed - config.car_brake * dt, min(speed + config.car_accel * dt, cruise))

        # Pure pursuit 计算目标前轮转角，再施加转向角、舵速和一阶响应限制。
        dx, dy = tx - x, ty - y
        lateral = dy * cos(heading) - dx * sin(heading)
        desired = atan2(2 * config.wheelbase * lateral, dx * dx + dy * dy)
        desired = max(-max_steer, min(max_steer, desired))
        new_steer = steer + max(-steer_step, min(steer_step, response * (desired - steer)))
        travel = 0.5 * (speed + new_speed) * dt
        turn = travel * tan(0.5 * (steer + new_steer)) / config.wheelbase
        # 将该子步视为常曲率圆弧。小半径转向时弦长会小于实际行程。
        chord = travel * sin(turn / 2) / (turn / 2) if turn else travel
        x += chord * cos(heading + turn / 2)
        y += chord * sin(heading + turn / 2)
        heading, steer, speed = heading + turn, new_steer, new_speed

    if positions.min() < 0 or positions.max() > side:
        raise ValueError("车辆无法在地图内跟踪给定路线，请减小 car_speed 或增大地图和停车容差")
    if roads:
        axes = road_axes(side)
        deviation = np.abs(positions[:, :, None] - axes).min(axis=(1, 2))
        if (deviation.max() > ROAD_WIDTH_M / 2 or positions.min() < axes[0] - ROAD_WIDTH_M / 2
                or positions.max() > axes[-1] + ROAD_WIDTH_M / 2):
            raise ValueError("车辆偏离道路，请减小 car_speed 或提高转向响应速度")
    positions /= scale
    goals /= scale
    if fixed:
        positions[0, 0] = goals[:, 1] = config.grid_size - 1
    return positions, tuple(goals[0].tolist()), goals, speeds
