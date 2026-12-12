"""命名观测到网络特征的唯一编码入口。"""
import numpy as np

DEFAULT_OBSERVATION_FEATURES = (
    "uav_pos", "uav_speed", "uav_goal", "car_pos", "time",
    "sensing_progress", "sensing_complete", "sensing_failed",
    "relative_car", "relative_uav_goal", "car_move_phase",
    "observation_age", "has_observation",
)


def resolve_features(config, names):
    """连续模式的默认输入包括速度向量。手动选取部分特征的消融实验保持原样。"""
    if (config.motion_model == "continuous" and "uav_velocity" not in names
            and set(DEFAULT_OBSERVATION_FEATURES).issubset(names)):
        return (*names, "uav_velocity")
    return names


def observation_features(observation, config):
    scale = config.grid_size - 1
    uav = np.asarray(observation["uav_pos"], dtype=np.float64)
    goal = np.asarray(observation["uav_goal"], dtype=np.float64)

    if observation["has_observation"]:
        car = np.asarray(observation["car_pos"], dtype=np.float64)
        car_position, relative_car = car / scale, (car - uav) / scale
    else:
        car_position, relative_car = (0, 0), (0, 0)

    continuous = config.motion_model == "continuous"
    features = {
        "uav_pos": uav / scale,
        "uav_speed": observation["uav_speed"] / (config.uav_max_speed if continuous else 2),
        "uav_goal": goal / scale,
        "car_pos": car_position,
        "time": observation["time"] / config.max_steps,
        "sensing_progress": observation["sensing_progress"] / config.sensing_steps,
        "sensing_complete": observation["sensing_complete"],
        "sensing_failed": observation["sensing_failed"],
        "relative_car": relative_car,
        "relative_uav_goal": (goal - uav) / scale,
        "car_move_phase": 0.0 if continuous else (observation["time"] % config.car_move_every) / config.car_move_every,
        "observation_age": observation["observation_age"] / config.max_steps,
        "has_observation": observation["has_observation"],
    }
    if continuous:
        features["uav_velocity"] = np.asarray(observation["uav_velocity"]) / config.uav_max_speed
    return features


# 各特征的数值维度；rule_action 为外推规则所选动作的 17 维 one-hot，不在默认特征中。
FEATURE_SIZES = {
    "uav_pos": 2, "uav_speed": 1, "uav_velocity": 2, "uav_goal": 2, "car_pos": 2, "time": 1,
    "sensing_progress": 1, "sensing_complete": 1, "sensing_failed": 1,
    "relative_car": 2, "relative_uav_goal": 2, "car_move_phase": 1,
    "observation_age": 1, "has_observation": 1, "rule_action": 17, "car_velocity": 2,
}


def rule_action_onehot(observation, config, action=None):
    """编码策略指定的建议动作。单独调用时默认采用线性外推贪心。"""
    from .environment import ACTIONS  # 延迟导入：environment 不依赖本模块，但避免循环
    from .extrapolate_pursuit import ExtrapolatePursuit
    onehot = np.zeros(len(ACTIONS), dtype=np.float32)
    if action is None:
        action = ExtrapolatePursuit(config).choose_action(observation, np.ones(len(ACTIONS), dtype=bool))
    onehot[action] = 1.0
    return onehot


def feature_slice(feature_names, name):
    """特征 name 在拼接向量中的位置。"""
    start = sum(FEATURE_SIZES[n] for n in feature_names[:list(feature_names).index(name)])
    return slice(start, start + FEATURE_SIZES[name])


def encode_observation(observation, config, feature_names=DEFAULT_OBSERVATION_FEATURES, *, suggested_action=None):
    feature_names = resolve_features(config, feature_names)
    features = observation_features(observation, config)
    if "uav_velocity" in feature_names and config.motion_model != "continuous":
        raise ValueError("uav_velocity 仅用于连续运动模型")
    if "car_velocity" in feature_names:
        from .prediction import observed_motion
        if config.motion_model == "continuous":
            cells_per_step = observed_motion(observation["car_history"], move_every=None)
            features["car_velocity"] = cells_per_step * config.meters_per_cell / (config.decision_dt * config.car_speed)
        else:
            features["car_velocity"] = observed_motion(observation["car_history"], config.car_move_every)
    if "rule_action" in feature_names:
        features["rule_action"] = rule_action_onehot(observation, config, suggested_action)
    return np.concatenate([
        np.asarray(features[name], dtype=np.float32).reshape(-1)
        for name in feature_names
    ])
