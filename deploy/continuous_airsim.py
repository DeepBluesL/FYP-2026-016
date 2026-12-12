"""用 ProjectAirSim 的 FastPhysics 车和四旋翼验证连续策略。运行 python -m deploy.continuous_airsim --help。"""

import argparse
import asyncio
from dataclasses import asdict
import json
import math
from pathlib import Path

from deploy.policy import Policy
from uav_demo.dynamics import velocity_command
from uav_demo.environment import GridWorldEnv


def prepare_scene(env, config_dir, output, origin):
    """沿用 SDK 示例机器人，把 FYP 的东、北坐标变换到同一 NED 场景。"""
    from projectairsim.utils import load_scene_config_as_dict

    cfg = env.config
    step_ms = cfg.decision_dt * 1000 / cfg.physics_substeps
    if step_ms < 1 or not math.isclose(step_ms, round(step_ms), abs_tol=1e-8):
        raise ValueError("此场景采用 1 ms 仿真时钟，每个采样子步须为整毫秒")
    import commentjson
    scene = commentjson.loads((config_dir / "scene_basic_drone.jsonc").read_text(encoding="utf-8"))
    rover = commentjson.loads((config_dir / "scene_basic_rover.jsonc").read_text(encoding="utf-8"))["actors"][0]
    scene["actors"].append(rover)
    scene["id"] = "SceneFypContinuous"
    scene["clock"].update({"pause-on-start": True, "step-ns": 1_000_000, "real-time-update-rate": 1_000_000})
    dx, dy = env.car_trajectory[1] - env.car_trajectory[0]
    for actor, point, yaw in ((scene["actors"][0], cfg.uav_start, 0.),
                              (rover, env.car_pos, math.degrees(math.atan2(dx, dy)))):
        north = origin[0] + point[1] * cfg.meters_per_cell
        east = origin[1] + point[0] * cfg.meters_per_cell
        actor["origin"] = {"xyz": f"{north} {east} -4", "rpy-deg": f"0 0 {yaw}"}
    output.mkdir(parents=True, exist_ok=True)
    scene_path = (output / "scene_fyp.jsonc").resolve()
    scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")
    # SDK 校验场景和两个机器人。相对的机器人文件名由 config_dir 解析。
    load_scene_config_as_dict(str(scene_path), str(config_dir))
    return scene_path


def read_sample(drone, rover, origin, scale):
    def position(state):
        p = state["pose"]["position"]
        return (p["y"] - origin[1]) / scale, (p["x"] - origin[0]) / scale

    aircraft = drone.get_ground_truth_kinematics()
    vehicle = rover.get_ground_truth_kinematics()
    aircraft = aircraft.get("kinematics", aircraft)
    vehicle = vehicle.get("kinematics", vehicle)
    speed = aircraft["twist"]["linear"]
    q = vehicle["pose"]["orientation"]
    yaw = math.atan2(2 * (q["w"] * q["z"] + q["x"] * q["y"]), 1 - 2 * (q["y"]**2 + q["z"]**2))
    return (position(aircraft), (speed["y"], speed["x"]), position(vehicle)), yaw


def rover_controls(env, yaw, reference, speeds):
    """追踪前视点。按示例驱动轮的半径 0.457 m、摩擦系数 1 和最大力矩 50 估计油门。"""
    cfg = env.config
    index = min(env.time + max(1, round(.8 / cfg.decision_dt)), cfg.max_steps)
    dx, dy = (reference[index] - env.car_pos) * cfg.meters_per_cell
    lateral = dx * math.cos(yaw) - dy * math.sin(yaw)
    angle = math.atan2(2 * cfg.wheelbase * lateral, dx * dx + dy * dy)
    limit = min(math.radians(cfg.max_steer_deg), math.pi / 4)
    steering = max(-limit, min(limit, angle)) / (math.pi / 4)
    target_speed = float(speeds[env.time + 1])
    if cfg.car_route == "fixed":
        remaining = math.dist(env.car_pos, env.car_goal) * cfg.meters_per_cell
        if remaining <= cfg.goal_radius * cfg.meters_per_cell:
            return 0., 0., 1.
        # 实际车辆可能落后于参考车，参考车停车后继续低速驶向终点。
        target_speed = min(max(target_speed, min(1., remaining)), math.sqrt(2 * cfg.car_brake * remaining))
    engine = (target_speed + 0.35 * (target_speed - env.car_speed)) / (50 * .457)
    return max(0., min(1., engine)), steering, 0.


async def run_mission(policy, env, world, drone, rover, origin, down):
    cfg = env.config
    reference = env.car_trajectory.copy()
    speeds = env.car_speeds[::cfg.physics_substeps].copy()
    sample, yaw = read_sample(drone, rover, origin, cfg.meters_per_cell)
    obs, info = env.start_measured(*sample)
    records = [dict(info, action=None, reward=0.)]
    ticks = round(cfg.decision_dt * 1000 / cfg.physics_substeps)
    while True:
        action = policy.act(obs)
        east, north = velocity_command(action, cfg)
        t0 = world.get_sim_time()
        # 超时略早于最后一个 1 ms tick，避免浮点时长舍入造成暂停时仍在等待下一帧。
        flight = await drone.move_by_velocity_z_async(v_north=north, v_east=east, z=down,
                                                       duration=cfg.decision_dt - .0005)
        drive = await rover.set_rover_controls(*rover_controls(env, yaw, reference, speeds))
        if not await drive:
            raise RuntimeError("模拟器未接受小车控制")
        measurements = []
        for _ in range(cfg.physics_substeps):
            world.continue_for_n_steps(ticks)
            sample, yaw = read_sample(drone, rover, origin, cfg.meters_per_cell)
            measurements.append(sample)
        if world.get_sim_time() - t0 != ticks * cfg.physics_substeps * 1_000_000:
            raise RuntimeError("ProjectAirSim 时钟与决策周期不一致")
        if not await asyncio.wait_for(flight, timeout=5):
            raise RuntimeError("模拟器未完成 UAV 速度命令")
        obs, reward, terminated, truncated, info = env.step(action, measurements=measurements)
        records.append(dict(info, action=action, reward=reward))
        if terminated or truncated:
            return records


async def simulate(policy, env, args, scene):
    from projectairsim import Drone, ProjectAirSimClient, Rover, World

    client = ProjectAirSimClient()
    client.connect()
    try:
        world = World(client, str(scene), sim_config_path=str(args.config_dir))
        drone, rover = Drone(client, world, "Drone1"), Rover(client, world, "Rover1")
        world.continue_for_n_steps(2000)
        world.resume()
        if not (rover.enable_api_control() and rover.arm() and drone.enable_api_control() and drone.arm()):
            raise RuntimeError("模拟器未交出两台机器人的控制权")
        try:
            if not await (await drone.takeoff_async()):
                raise RuntimeError("起飞失败")
            x, y = env.config.uav_start
            north = args.origin[0] + y * env.config.meters_per_cell
            east = args.origin[1] + x * env.config.meters_per_cell
            if not await (await drone.move_to_position_async(north, east, -args.altitude, 3., timeout_sec=30)):
                raise RuntimeError("未到达初始高度")
            world.pause()
            return await run_mission(policy, env, world, drone, rover, args.origin, -args.altitude)
        finally:
            world.resume()
            await (await rover.set_rover_controls(0., 0., 1.))
            await (await drone.land_async(timeout_sec=30))
            for actor in (rover, drone):
                actor.disarm()
                actor.disable_api_control()
    finally:
        client.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--seed", default=3_000_000, type=int)
    parser.add_argument("--config-dir", type=Path, default=Path(__file__).resolve().parents[2]
                        / "ProjectAirSim/client/python/example_user_scripts/sim_config")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/continuous_airsim"))
    parser.add_argument("--origin", nargs=2, type=float, default=(-500., 0.), metavar=("NORTH", "EAST"))
    parser.add_argument("--altitude", type=float, default=10., help="目标 NED 高度，传正数（米）")
    parser.add_argument("--prepare-only", action="store_true", help="只生成并校验场景，不连接模拟器")
    args = parser.parse_args()
    policy = Policy(args.checkpoint)
    if policy.config.motion_model != "continuous" or policy.agent.config.needs_true_trajectory:
        parser.error("需要不读取未来真值的连续运动 checkpoint")
    if args.altitude <= 0:
        parser.error("--altitude 必须为正")
    env = GridWorldEnv(policy.config)
    env.reset(args.seed)
    scene = prepare_scene(env, args.config_dir, args.output_dir, args.origin)
    print(f"Validated scene: {scene}")
    if args.prepare_only:
        return
    records = asyncio.run(simulate(policy, env, args, scene))
    summary = dict(backend="projectairsim", policy=policy.agent.config.algorithm, seed=args.seed,
                   rule_prior=policy.agent.config.rule_prior, rule_source=policy.agent.config.rule_source,
                   rule_controller=policy.agent.config.rule_controller,
                   rule_as_feature="rule_action" in policy.agent.config.observation_features and policy.agent.config.rule_action_input,
                   success=records[-1]["success"], elapsed_s=records[-1]["elapsed_s"],
                   checkpoint=str(args.checkpoint.resolve()))
    episode = dict(summary=summary, config=asdict(env.config), car_goal=env.car_goal,
                   car_trajectory=[r["car_pos"] for r in records], records=records)
    (args.output_dir / "episode.json").write_text(json.dumps(episode, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
