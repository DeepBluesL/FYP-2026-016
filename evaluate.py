"""独立测试 DQN 或学习模型拦截控制器，记录感知、到达及严格的等车指标。"""

import argparse
import csv
import json
from pathlib import Path

from uav_demo.agent import DQNAgent
from uav_demo.ppo import PPOAgent
from uav_demo.environment import GridWorldEnv


def check_test_seeds(agent, seed: int, episodes: int) -> None:
    """区间均为左闭右开；预测器内部留出路线也不能作为最终测试路线。"""
    if seed < 0 or episodes < 1:
        raise ValueError("测试 seed 必须非负，episodes 必须为正整数")
    cfg = agent.config
    metadata = getattr(agent, "run_metadata", None)
    train_start = metadata["run_train_seed_start"] if metadata else cfg.seed
    train_end = metadata["run_train_seed_end_exclusive"] if metadata else cfg.seed + cfg.episodes
    ranges = [("策略训练", train_start, train_end),
              ("验证", cfg.eval_seed, cfg.eval_seed + cfg.eval_episodes)]
    if agent.motion_predictor is not None:
        ranges.append(("车辆预测器训练/验证/测试", cfg.prediction_seed,
                       cfg.prediction_seed + cfg.prediction_routes))
    for name, start, end in ranges:
        if seed < end and seed + episodes > start:
            raise ValueError(f"测试种子与{name}区间 [{start}, {end}) 重叠")
    if metadata:
        if not metadata["run_complete"]:
            raise ValueError("训练运行尚未完成，最终测试需要完整运行的数据范围")
        if seed < metadata["test_seed_start"] or seed + episodes > metadata["test_seed_end_exclusive"]:
            raise ValueError("测试范围必须位于训练前指定的固定测试集中")


def evaluate_episode(agent, env, seed: int, controller=None) -> dict:
    observation, info = env.reset(seed=seed)
    if controller is not None:
        controller.reset()
    first_observation_step = observation["time"] if observation["has_observation"] else None
    unobserved_steps = 0
    first_contact = 0 if info["contact"] else None
    sensing_complete_step, pre_contact_hover_steps, hover_streak = None, 0, 0
    early_goal = info["uav_reached_goal"] and not info["sensing_finished"]
    waiting_contact, total_reward = False, 0.0
    while True:
        unobserved_steps += int(not observation["has_observation"])
        old_position = tuple(info["uav_pos"])
        action = (agent.choose_action(observation, epsilon=0.0, mask=env.valid_action_mask())
                  if controller is None else controller.choose_action(observation, env.valid_action_mask()))
        observation, reward, terminated, truncated, info = env.step(action)
        if first_observation_step is None and observation["has_observation"]:
            first_observation_step = observation["time"]
        total_reward += reward
        stationary_hover = action == 0 and (info["uav_speed"] <= env.config.stop_speed if env.continuous
                                             else tuple(info["uav_pos"]) == old_position)
        if first_contact is None:
            if info["contact"] or info.get("contact_duration_s", 0) > 0:
                first_contact = info["time"]
                waiting_contact = stationary_hover and hover_streak >= 2
            else:
                pre_contact_hover_steps += int(stationary_hover)
                hover_streak = hover_streak + 1 if stationary_hover else 0
        if info["sensing_complete"] and sensing_complete_step is None:
            sensing_complete_step = info["time"]
        early_goal |= info["uav_reached_goal"] and not info["sensing_finished"]
        if terminated or truncated:
            return {"first_observation_step": first_observation_step, "unobserved_steps": unobserved_steps,
                    "seed": seed, "success": info["success"],
                    "sensing_failed": info["sensing_failed"], "sensing_complete": info["sensing_complete"],
                    "uav_reached_goal": info["uav_reached_goal"], "steps": info["time"],
                    "travel_distance": info["travel_distance"], "total_reward": total_reward,
                    "first_contact_step": first_contact, "sensing_complete_step": sensing_complete_step,
                    "early_goal_before_sensing": early_goal, "pre_contact_hover_steps": pre_contact_hover_steps,
                    "waiting_contact": waiting_contact}


def main() -> None:
    parser = argparse.ArgumentParser(description="当前状态策略的独立测试，不使用 Oracle 控制动作。")
    parser.add_argument("--policy", choices=("dqn", "ppo", "predictive", "extrapolate"), default="dqn")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/current_prediction_20261022/wait_train/best_model.pt"))
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/current_prediction_20261022/wait_test"))
    args = parser.parse_args()
    try:
        agent_type = PPOAgent if args.policy == "ppo" else DQNAgent
        agent, config = agent_type.load(args.checkpoint)
        metadata = agent.run_metadata
        if args.seed is None:
            args.seed = metadata["test_seed_start"] if metadata else 3_000_000
        if args.episodes is None:
            args.episodes = metadata["test_seed_end_exclusive"] - args.seed if metadata else 100
        check_test_seeds(agent, args.seed, args.episodes)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    baseline = args.policy == "extrapolate"
    env = GridWorldEnv(config, expose_truth=not baseline and agent.config.needs_true_trajectory)
    controller = None
    if baseline:
        from uav_demo.extrapolate_pursuit import ExtrapolatePursuit
        controller = ExtrapolatePursuit(config)
    if args.policy == "predictive":
        from uav_demo.predictive_planner import PredictivePlanner
        if agent.motion_predictor is None:
            parser.error("预测拦截策略需要车辆运动预测器")
        controller = PredictivePlanner(agent.motion_predictor, config)
    rows = [evaluate_episode(agent, env, seed, controller) for seed in range(args.seed, args.seed + args.episodes)]
    rate = lambda field: sum(bool(row[field]) for row in rows) / len(rows)
    successful = [row for row in rows if row["success"]]
    summary = {"policy": args.policy, "known_future": not baseline and (getattr(agent.motion_predictor, "model_type", None) == "oracle"
                        if args.policy == "predictive" else agent.config.network_uses_true_future), "checkpoint": str(args.checkpoint.resolve()),
               "run_metadata": agent.run_metadata,
               "known_car_goal": False, "observation_delay": config.observation_delay,
               "motion_model": config.motion_model,
               "prediction_steps": [1] if baseline else (list(range(controller.horizon + config.sensing_steps))
                                    if controller is not None else
                                    list(agent.config.prediction_steps) if agent.motion_predictor is not None else []),
               "observation_features": [] if baseline else list(agent.config.observation_features),
               "planning_horizon": getattr(controller, "horizon", None),
               "motion_prediction": baseline or agent.motion_predictor is not None, "episodes": len(rows),
               "seed_start": args.seed, "seed_end_inclusive": args.seed + args.episodes - 1,
               "success_rate": rate("success"), "sensing_completion_rate": rate("sensing_complete"),
               "sensing_failure_rate": rate("sensing_failed"), "uav_goal_rate": rate("uav_reached_goal"),
               "early_goal_before_sensing_rate": rate("early_goal_before_sensing"),
               "waiting_contact_rate": rate("waiting_contact"),
               "successful_waiting_contact_count": sum(row["waiting_contact"] for row in successful),
               "mean_completion_steps": sum(row["steps"] if row["success"] else config.max_steps for row in rows) / len(rows),
               "mean_acquisition_step_when_collected": (sum(row["sensing_complete_step"] for row in rows if row["sensing_complete"]) / sum(row["sensing_complete"] for row in rows) if any(row["sensing_complete"] for row in rows) else None),
               "mean_success_steps": sum(row["steps"] for row in successful) / len(successful) if successful else None,
               "mean_reward": sum(row["total_reward"] for row in rows) / len(rows),
               "mean_travel_distance": sum(row["travel_distance"] for row in rows) / len(rows)}
    if env.continuous:
        summary.update(car_route=config.car_route, decision_dt=config.decision_dt, meters_per_cell=config.meters_per_cell,
                       side_m=(config.grid_size - 1) * config.meters_per_cell,
                       sensing_radius_m=config.sensing_radius * config.meters_per_cell,
                       sensing_required_s=config.sensing_steps * config.decision_dt,
                       timeout_s=config.max_steps * config.decision_dt,
                       mean_completion_s=summary["mean_completion_steps"] * config.decision_dt,
                       mean_travel_m=summary["mean_travel_distance"] * config.meters_per_cell)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
