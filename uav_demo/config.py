"""集中管理场景参数和训练参数；修改默认值后重新训练即可。"""

from .observation import DEFAULT_OBSERVATION_FEATURES

from dataclasses import dataclass
import math

ACTIVATION_NAMES = ("relu", "leaky_relu", "tanh", "silu")


def validate_network_settings(hidden_sizes, activation, leaky_relu_slope) -> tuple[int, ...]:
    """构造 QNetwork 时校验网络结构。"""
    if not isinstance(hidden_sizes, (tuple, list)) or not hidden_sizes:
        raise ValueError("hidden_sizes 必须是非空的正整数列表或元组")
    if any(isinstance(width, bool) or not isinstance(width, int) or width < 1 for width in hidden_sizes):
        raise ValueError("hidden_sizes 中每层宽度必须是正整数")
    if activation not in ACTIVATION_NAMES:
        raise ValueError(f"activation 必须是 {ACTIVATION_NAMES} 中的一种")
    if (
            isinstance(leaky_relu_slope, bool)
            or not isinstance(leaky_relu_slope, (int, float))
            or not math.isfinite(leaky_relu_slope)
            or not 0 <= leaky_relu_slope <= 1
    ):
        raise ValueError("leaky_relu_slope 必须是 [0, 1] 内的有限数")
    return tuple(hidden_sizes)


@dataclass
class EnvConfig:
    grid_size: int = 50
    max_steps: int | None = None
    uav_start: tuple[float, float] = (0, 0)
    uav_goal: tuple[float, float] = (49, 49)
    initial_speed: int = 1

    car_move_every: int = 1  # 每隔多少个环境步移动 1 格；1 为每步一格，2 为两步一格
    observation_delay: int = 0  # 车辆的延迟观测环境step
    car_straight_prob: float = 0.65
    car_turn_prob: float = 0.15  # 左、右转各自的基础概率
    car_reverse_prob: float = 0.05
    car_goal_bias: float = 1.0  # 用 exp(bias * 靠近终点的距离) 加权方向
    # fixed：起点右下角、终点左上角，按时到站并停留；random：每局随机起点（离 UAV 起点 8–15 格）
    # 和随机目的地（至少 20 格外），到达后换新目的地继续行驶，策略无法从训练中记住路线。
    car_route: str = "fixed"

    sensing_radius: float | None = None
    sensing_steps: int | None = None
    sensing_mode: str = "consecutive"  # 或 cumulative

    step_penalty: float = -0.1
    progress_reward: float = 0.2
    progress_to_contact_boundary: bool = True  # 到感知范围即可，范围内不奖励继续贴近车中心
    movement_penalty: float = -0.1  # 每格实际飞行距离的小代价，允许悬停等车节省路程
    contact_reward: float = 2.0
    sensing_complete_reward: float = 50.0
    sensing_failure_penalty: float = -100.0  # 车辆到终点时仍未完成采集，仅扣一次
    failed_return_progress_scale: float = 0.1  # 失败后的导航塑形弱化，不让返航抵消失败代价
    success_reward: float = 100.0
    invalid_move_penalty: float = -1.0
    timeout_penalty: float = -10.0
    auto_return: bool = False  # 采集结束后只允许沿最短路径飞向终点的动作；返程不再交给策略学习
    # True：进度与接触奖励改为势函数塑形 γΦ(s')−Φ(s)（Φ = −进度权重·距离 + 接触奖励·采集进度，
    # 终止时 Φ=0，不改变最优策略，也不能靠反复进出刷分）；不再计非法移动扣分（动作掩码已屏蔽）；
    # 随机路线超时仍未采完按采集失败扣分，而不是只扣超时分。
    reward_v2: bool = False
    shaping_gamma: float = 0.99  # reward_v2 势函数塑形的折扣，应与 DQN 的 gamma 一致

    # 连续模式的坐标、距离仍以格为单位。控制器使用秒、米和 m/s。
    motion_model: str = "grid"
    meters_per_cell: float | None = None
    decision_dt: float = 0.2
    physics_substeps: int = 10
    uav_max_speed: float = 10.0
    uav_accel: float = 8.0
    uav_tau: float = 0.4
    car_speed: float = 5.0
    car_accel: float = 3.0
    car_brake: float = 5.0
    wheelbase: float = 2.45
    max_steer_deg: float = 40.0
    steer_rate_deg: float = 100.0
    steer_tau: float = 0.2
    goal_radius: float | None = None
    stop_speed: float = 0.25

    def __post_init__(self):
        roads = self.car_route == "roads"
        if roads and self.motion_model != "continuous":
            raise ValueError("道路场景需要 motion_model='continuous'")
        # 仅道路场景采用 245 m 地图。保持原来 2 m 感知半径和 0.6 m 到站容差。
        if self.meters_per_cell is None:
            self.meters_per_cell = 5.0 if roads else 1.0
        if roads and (self.decision_dt <= 0 or self.meters_per_cell <= 0
                      or not math.isfinite(self.decision_dt) or not math.isfinite(self.meters_per_cell)):
            raise ValueError("decision_dt 和 meters_per_cell 必须为正有限数")
        if self.max_steps is None:
            self.max_steps = math.ceil(90 / self.decision_dt) if roads else 150
        if self.sensing_steps is None:
            self.sensing_steps = math.ceil(2 / self.decision_dt) if roads else 5
        if self.sensing_radius is None:
            self.sensing_radius = 2.0 / self.meters_per_cell if roads else 2.0
        if self.goal_radius is None:
            self.goal_radius = 0.6 / self.meters_per_cell if roads else 0.6
        if self.motion_model not in ("grid", "continuous"):
            raise ValueError("motion_model 必须为 grid 或 continuous")
        if self.motion_model == "grid":
            return
        for name in ("physics_substeps", "max_steps", "sensing_steps", "grid_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} 必须为正整数")
        for name in MOTION_PARAMETERS:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须为正有限数")
        if self.max_steer_deg >= 90 or self.stop_speed >= min(self.car_speed, self.uav_max_speed / 2):
            raise ValueError("最大转角必须小于 90 度，停车阈值须低于车辆巡航和 UAV 低档速度")
        if self.car_route not in ("fixed", "random", "roads") or self.sensing_mode not in ("consecutive", "cumulative"):
            raise ValueError("无效的车辆路线或采集模式")
        if type(self.observation_delay) is not int or self.observation_delay < 0:
            raise ValueError("observation_delay 必须为非负整数")
        if self.grid_size < 2 or not math.isfinite(self.sensing_radius) or self.sensing_radius < 0:
            raise ValueError("地图边长至少为 2，采集半径须非负")
        for point in (self.uav_start, self.uav_goal):
            if len(point) != 2 or not all(0 <= x <= self.grid_size - 1 for x in point):
                raise ValueError("UAV 起终点须在地图内")


MOTION_PARAMETERS = {
    "meters_per_cell": "每格米数", "decision_dt": "决策间隔 (s)", "physics_substeps": "每次决策的物理子步数",
    "uav_max_speed": "UAV 高档速度 (m/s)，低档取一半", "uav_accel": "水平加速度上限 (m/s²)",
    "uav_tau": "速度响应时间常数 (s)", "car_speed": "车辆巡航速度 (m/s)",
    "car_accel": "车辆加速度 (m/s²)", "car_brake": "制动减速度 (m/s²)", "wheelbase": "轴距 (m)",
    "max_steer_deg": "最大前轮转角 (°)", "steer_rate_deg": "转角变化上限 (°/s)",
    "steer_tau": "转向响应时间常数 (s)", "goal_radius": "到站位置容差 (格)", "stop_speed": "停车速度阈值 (m/s)",
}


def add_motion_arguments(parser):
    group = parser.add_argument_group("运动模型（物理参数只用于 continuous）")
    group.add_argument("--motion-model", choices=("grid", "continuous"), help="默认 grid，加载权重时跟随模型")
    group.add_argument("--car-route", choices=("fixed", "random", "roads"),
                       help="fixed 固定起终点，random 随机路线，roads 245 m 道路网（连续模式）")
    group.add_argument("--max-steps", type=int, help="任务步数上限，roads 默认 90 秒，其他场景默认 150 步")
    group.add_argument("--sensing-steps", type=int, help="采集时长（决策步），roads 默认 2 秒，其他场景默认 5 步")
    group.add_argument("--sensing-radius", type=float, help="采集半径（格），roads 默认 2 m，其他场景默认 2 格")
    defaults = EnvConfig()
    for name, help_text in MOTION_PARAMETERS.items():
        default = getattr(defaults, name)
        if name in ("meters_per_cell", "goal_radius"):
            help_text += "（roads 默认 5 m/格、到站容差 0.6 m）"
        group.add_argument("--" + name.replace("_", "-"), type=type(default),
                           help=f"{help_text}，默认 {default}")


def motion_kwargs(args):
    names = ("motion_model", "car_route", "max_steps", "sensing_steps", "sensing_radius", *MOTION_PARAMETERS)
    values = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
    if values.get("car_route") == "roads":
        values.setdefault("motion_model", "continuous")
    return values


@dataclass
class TrainConfig:
    episodes: int = 1500
    total_steps: int | None = None
    eval_every_steps: int | None = None  # 默认 rollout_steps 的 10 倍
    test_seed: int = 3_000_000
    test_episodes: int = 200  # 与 spec 的表3 测试（3000000 起 200 条路线）一致
    batch_size: int = 64
    learning_rate: float = 0.0005
    gamma: float = 0.99

    replay_capacity: int = 50_000
    learning_starts: int = 1000
    train_every: int = 4
    target_update_every: int = 250  # 梯度更新次数
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 60_000

    hidden_sizes: tuple[int, ...] | None = None  # 每个元素定义一个隐藏层的宽度
    activation: str | None = None  # 未指定时，PPO 使用 tanh，DQN 使用 leaky_relu
    leaky_relu_slope: float = 0.01
    seed: int = 42
    device: str = "cpu"
    torch_threads: int = 1
    eval_every: int = 100
    eval_episodes: int = 50  # 验证局数；太少会让最佳模型的挑选不稳定
    eval_seed: int = 1_000_000
    log_every: int = 25

    use_motion_prediction: bool = True
    prediction_routes: int = 1000  # 三组路线的总数，不受 DQN episodes 限制
    prediction_seed: int = 100_000
    prediction_split_seed: int = 42
    prediction_model_type: str = "lstm"
    prediction_point: str = "disk"
    rule_source: str = "linear"
    rule_controller: str = "greedy"
    prediction_tcn_blocks: int = 4
    prediction_tcn_kernel_size: int = 3
    prediction_var_lags: int = 4  # VAR 使用最近多少个报告时刻的位置
    prediction_learning_rate: float = 0.001
    prediction_batch_size: int = 32
    prediction_device: str = "auto"
    prediction_hidden_size: int = 256
    prediction_head_size: int = 128
    prediction_num_layers: int = 1
    prediction_epochs: int = 20

    observation_features: tuple[str, ...] = DEFAULT_OBSERVATION_FEATURES
    prediction_steps: tuple[int, ...] = (4, 8, 12)
    # >0 时启用外推规则先验：Q 值上规则动作 0、其余动作 −rule_prior（log 概率形式），
    # 被拟合的 Q 不含先验，先验只进入动作选择和下一步目标，偏离规则持续有代价（参考残差 Q 学习）。
    # rule_action 可选：缺省时规则动作单独用于先验，不进入网络输入。
    rule_prior: float = 0.0
    algorithm: str = "dqn"
    rollout_steps: int = 1024
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    target_kl: float = 0.01
    policy_lr: float = 3e-4
    value_lr: float = 1e-3
    train_pi_iters: int | None = None  # 未指定时为 80
    train_v_iters: int | None = None  # 未指定时为 80
    update_iters: int | None = None  # 兼容旧配置；独立字段优先
    # False：规则动作只用于先验，不进网络输入（仍存进经验，供先验读取）；需 rule_prior > 0。
    rule_action_input: bool = True

    @property
    def needs_true_trajectory(self):
        return self.rule_source == "oracle" or (self.use_motion_prediction and self.prediction_model_type == "oracle")

    @property
    def network_uses_true_future(self):
        return (self.rule_source == "oracle" and ("rule_action" in self.observation_features or self.rule_prior > 0)
                or self.use_motion_prediction and self.prediction_model_type == "oracle")

    def __post_init__(self):
        if self.hidden_sizes is None:
            self.hidden_sizes = (128, 128, 128) if self.algorithm == "dqn" else (64, 64, 64)
        if not self.rule_action_input and (self.rule_prior <= 0 or self.algorithm != "dqn"):
            raise ValueError("rule_action_input=False 时规则动作只给 DQN 的规则先验用，需要 algorithm=dqn 且 rule_prior > 0")
        if self.rule_source not in ("linear", "predictor", "oracle"):
            raise ValueError("Unknown rule_source")
        if self.rule_controller not in ("greedy", "intercept"):
            raise ValueError("rule_controller 必须为 greedy 或 intercept")
        if self.rule_source == "predictor" and not self.use_motion_prediction:
            raise ValueError("rule_source=predictor requires motion prediction")
        if self.prediction_point not in ("mode", "disk"):
            raise ValueError("Unknown prediction_point")
