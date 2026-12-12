"""规则路网的随机目的地和转弯引导线。长度使用米，索引指向路口。"""

from itertools import product
from math import atan2, cos, hypot, pi, sin, sqrt


ROAD_WIDTH_M = 8.0
_DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def road_axes(side_m):
    """返回横路的 y 坐标和纵路的 x 坐标共用的中心线刻度。"""
    return tuple(side_m * i / 10 for i in (1, 3, 5, 7, 9))


def road_guide(config, side, min_radius, lookahead, steer_time, rng):
    """先选目的地，再从不掉头的最短路线中逐个路口选择出口。"""
    axes = road_axes(side)
    block = axes[1] - axes[0]
    radius = min(6., block / 5)
    if radius < 1.2 * min_radius or block <= ROAD_WIDTH_M:
        raise ValueError("路口容不下当前车辆的转弯半径，请增大地图或最大转角")
    lookahead = min(lookahead, .8 * radius)
    speed_limit = min(config.car_speed, lookahead / (2 * steer_time))
    # 横向加速度按 2.5 m/s² 估算弯道限速，实际运动由自行车模型积分。
    turn_speed = min(speed_limit, sqrt(2.5 * radius))
    # 直行经过路口后也要能在下个路口的弧线前完成减速。
    speed_limit = min(speed_limit, sqrt(turn_speed**2 + 2 * config.car_brake * (block - 2 * radius - lookahead)))
    arc = pi * radius / 2
    nodes = list(product(range(len(axes)), repeat=2))

    def point(node):
        return axes[node[0]], axes[node[1]]

    def pick(options):
        return options[rng.integers(len(options))]

    # 选靠近 UAV 的路段，在中段随机出发，两端都留出进入圆弧的空间。
    ux, uy = (v * config.meters_per_cell for v in config.uav_start)
    starts = []
    for node in nodes:
        x, y = point(node)
        for dx, dy in _DIRECTIONS:
            if (node[0] - dx, node[1] - dy) in nodes:
                distance = hypot(x - dx * block / 2 - ux, y - dy * block / 2 - uy)
                if .16 * side <= distance <= .42 * side:
                    starts.append((node, (dx, dy)))
    node, incoming = pick(starts)
    bx, by = point(node)
    offset = rng.uniform(.3, .7) * block
    x0, y0 = bx - incoming[0] * offset, by - incoming[1] * offset

    def exits(destination):
        # 沿任一轴向终点靠近一格，且排除来路。
        dx, dy = destination[0] - node[0], destination[1] - node[1]
        return [(i, j) for i, j in _DIRECTIONS if dx * i + dy * j > 0
                and (i, j) != (-incoming[0], -incoming[1])]

    def next_goal():
        return pick([end for end in nodes if 2 <= abs(end[0] - node[0]) + abs(end[1] - node[1]) <= 4
                     and exits(end)])

    goal = after = next_goal()
    outgoing = pick(exits(goal))

    def target(x, y):
        nonlocal node, bx, by, incoming, outgoing, goal, after
        # 路口为原点，u 沿来向，v 沿去向。转弯圆弧与两条道路中心线相切。
        while True:
            u = (x - bx) * incoming[0] + (y - by) * incoming[1]
            v = (x - bx) * outgoing[0] + (y - by) * outgoing[1]
            straight = incoming == outgoing
            if v < (0 if straight else radius):
                break
            incoming = outgoing
            node = node[0] + incoming[0], node[1] + incoming[1]
            bx, by = point(node)
            goal = after
            # 进入目的地路口前就选好下一站，避免到达后原地改变车头朝向。
            after = next_goal() if node == goal else goal
            outgoing = pick(exits(after))

        if straight:
            tx = bx + (u + lookahead) * incoming[0]
            ty = by + (u + lookahead) * incoming[1]
            return tx, ty, point(goal), speed_limit
        # s 是从弧线起点起算的有向路程，提前减速并沿圆弧寻找前视点。
        s = u + radius if u < -radius else radius * atan2(u + radius, radius - v)
        speed = min(speed_limit, sqrt(turn_speed**2 + 2 * config.car_brake * max(0., -s - lookahead)))
        ahead = s + lookahead
        if ahead < 0:
            a, b = ahead - radius, 0.
        elif ahead > arc:
            a, b = 0., radius + ahead - arc
        else:
            a, b = radius * (sin(ahead / radius) - 1), radius * (1 - cos(ahead / radius))
        tx = bx + a * incoming[0] + b * outgoing[0]
        ty = by + a * incoming[1] + b * outgoing[1]
        return tx, ty, point(goal if s < arc / 2 else after), speed

    return x0, y0, atan2(incoming[1], incoming[0]), 0., target
