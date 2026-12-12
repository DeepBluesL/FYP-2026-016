"""平飞多旋翼的速度响应。位置用格，速度用 m/s，时间用秒。"""

import math
import numbers

import numpy as np


# 格点模式用第三项作为步长，连续模式用它选择半速或全速。
ACTIONS = (
    (0, 0, 0),
    (0, 1, 1), (1, 0, 1), (0, -1, 1), (-1, 0, 1),
    (1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1),
    (0, 1, 2), (1, 0, 2), (0, -1, 2), (-1, 0, 2),
    (1, 1, 2), (1, -1, 2), (-1, 1, 2), (-1, -1, 2)
)


def velocity_command(action, config):
    if (not isinstance(action, numbers.Integral) or isinstance(action, bool)
            or not 0 <= action < len(ACTIONS)):
        raise ValueError(f"action 必须是 0..{len(ACTIONS) - 1} 的整数。")
    dx, dy, gear = ACTIONS[action]
    scale = config.uav_max_speed * gear / (2 * math.hypot(dx, dy)) if gear else 0.0
    return dx * scale, dy * scale


def brake_distance(speed, config):
    """持续发零速度指令，积分到静止的距离 (m)，包括末段的指数衰减。"""
    threshold = config.uav_accel * config.uav_tau
    if speed <= threshold:
        return speed * config.uav_tau
    return (speed * speed + threshold * threshold) / (2 * config.uav_accel)


def preview_uav(position, velocity, action, config, *, trace=None):
    """按速度误差向量限加速度。可选 trace 记录每个子步末的位置，供采集和里程计算。"""
    tx, ty = velocity_command(action, config)
    x, y = position
    vx, vy = velocity
    h = config.decision_dt / config.physics_substeps
    accel, tau = config.uav_accel, config.uav_tau
    threshold = accel * tau
    decay = math.exp(-h / tau)
    last = config.grid_size - 1
    invalid = False
    for _ in range(config.physics_substeps):
        # 速度差方向不变。先以最大加速度接近指令，进入线性区后按一阶系统精确积分。
        ex, ey = vx - tx, vy - ty
        error = math.hypot(ex, ey)
        if error <= threshold:
            ratio, area = decay, tau * (1 - decay)
        elif error - accel * h >= threshold:
            ratio = 1 - accel * h / error
            area = h * (1 + ratio) * 0.5
        else:
            t = (error - threshold) / accel
            tail = math.exp(-(h - t) / tau)
            ratio = threshold * tail / error
            area = (t * (error + threshold) * 0.5 + threshold * tau * (1 - tail)) / error
        x += (tx * h + ex * area) / config.meters_per_cell
        y += (ty * h + ey * area) / config.meters_per_cell
        vx, vy = tx + ex * ratio, ty + ey * ratio
        # 未经掩码的指令可能触墙。仅消除穿出边界的法向速度，保留切向运动。
        if x < 0 or x > last:
            invalid |= x < -1e-10 or x > last + 1e-10
            vx = max(0., vx) if x < 0 else min(0., vx)
            x = min(last, max(0., x))
        if y < 0 or y > last:
            invalid |= y < -1e-10 or y > last + 1e-10
            vy = max(0., vy) if y < 0 else min(0., vy)
            y = min(last, max(0., y))
        if trace is not None:
            trace.append((x, y))
    return (x, y), (vx, vy), bool(invalid)


def valid_uav_mask(position, velocity, config):
    """只放行本步不碰墙、下一步开始制动仍有足够空间的动作。"""
    mask = np.zeros(len(ACTIONS), dtype=bool)
    edge = config.grid_size - 1
    if any(p < 0 or p > edge for p in position):
        # 外部模拟器可能从边界外几厘米处起飞。保留真实位置，先低速向内修正。
        dx, dy = (1 if p < 0 else -1 if p > edge else 0 for p in position)
        mask[ACTIONS.index((dx, dy, 1))] = True
        return mask
    for action in range(len(ACTIONS)):
        (x, y), (vx, vy), invalid = preview_uav(position, velocity, action, config)
        if invalid:
            continue
        speed = math.hypot(vx, vy)
        k = brake_distance(speed, config) / (speed * config.meters_per_cell) if speed else 0.
        last = config.grid_size - 1 + 1e-10
        mask[action] = -1e-10 <= x + vx * k <= last and -1e-10 <= y + vy * k <= last
    if not mask.any():
        mask[0] = True  # 外部测量或强制动作已越过制动点时，尽力停车。
    return mask


def continuous_action_mask(position, velocity, config, sensing_finished):
    mask = valid_uav_mask(position, velocity, config)
    if config.auto_return and sensing_finished:
        from .planner import choose_continuous_action
        action = choose_continuous_action(position, velocity, config.uav_goal, mask, config)
        mask[:] = False
        mask[action] = True
    return mask


def contact_interval(uav_start, uav_end, car_start, car_end, radius):
    """子步内按相对线段求圆内停留的起止比例。两端都在圆外也可能穿过。"""
    x, y = uav_start[0] - car_start[0], uav_start[1] - car_start[1]
    dx, dy = uav_end[0] - car_end[0] - x, uav_end[1] - car_end[1] - y
    a = dx * dx + dy * dy
    b = x * dx + y * dy
    c = x * x + y * y - radius * radius
    if a == 0:
        return (0., 1.) if c <= 0 else (0., 0.)
    disc = b * b - a * c
    if disc <= 0:
        return 0., 0.
    root = math.sqrt(disc)
    start, end = max(0., (-b - root) / a), min(1., (-b + root) / a)
    return (float(start), float(end)) if end > start else (0., 0.)
