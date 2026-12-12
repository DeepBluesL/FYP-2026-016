"""把一次完整任务保存为轨迹图和 GIF；也可直接回放保存的 episode.json。

通过独立进程执行本模块，可将绘图依赖与 PyTorch 的 OpenMP 运行库隔离。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import EnvConfig


def policy_label(policy: str | None) -> str:
    """按保存的策略来源标注，避免将脚本或规划器回放误当成训练效果。"""
    if policy == "dqn":
        return "DQN (learned policy)"
    if policy == "ppo":
        return "PPO (learned policy)"
    if policy == "predictive":
        return "Vehicle forecast + intercept planner"
    if policy == "greedy_pursuit":
        return "Greedy pursuit (current position, no learning)"
    if policy in ("oracle", "oracle_heuristic"):
        return "Oracle heuristic (not learned)"
    if isinstance(policy, str) and policy.startswith("diagnostic"):
        return "DIAGNOSTIC (scripted, not learned)"
    return "Unknown policy"


def save_motion_plot(config, records, path):
    """动作记录在子步执行后的帧。阶梯线从该动作开始生效的时间画起。"""
    import matplotlib.pyplot as plt
    from .dynamics import velocity_command

    time = np.asarray([r["elapsed_s"] for r in records])
    velocity = np.asarray([r["uav_velocity"] for r in records])
    commands = np.asarray([velocity_command(r["action"], config) for r in records[1:]])
    steering = "car_steer_deg" in records[0]
    fig, axes = plt.subplots(3 if steering else 2, 1, figsize=(9, 6.4), sharex=True,
                             layout="constrained", facecolor="#FAFBFD")
    try:
        for j, direction in enumerate(("East", "North")):
            axes[j].stairs(commands[:, j], time, baseline=None, color="#8753B7", linestyle="--",
                           label="Velocity command")
            axes[j].plot(time, velocity[:, j], color="#2463CC", lw=2, label="UAV velocity")
            axes[j].set_ylabel(f"{direction} (m/s)")
        if steering:
            axes[2].plot(time, [r["car_target_steer_deg"] for r in records], "--", color="#8753B7",
                         label="Steering target")
            axes[2].plot(time, [r["car_steer_deg"] for r in records], color="#D98216", lw=2,
                         label="Front wheel angle")
            axes[2].set_ylabel("Steering (deg)")
        for i, ax in enumerate(axes):
            ax.grid(color="#E2E8F0")
            ax.spines[["top", "right"]].set_visible(False)
            if i != 1:
                ax.legend(loc="lower right", bbox_to_anchor=(1, 1.02), borderaxespad=0,
                          ncols=2, frameon=False, fontsize=9)
        axes[0].set_title("Command and response", loc="left", color="#192D45", weight="bold")
        axes[-1].set(xlabel="Simulation time (s)", xlim=(0, time[-1]))
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)


def render_episode(
    config: EnvConfig,
    car_trajectory: np.ndarray,
    car_goal: tuple[float, float],
    records: list[dict],
    output_dir: Path,
    *,
    save_gif: bool = True,
    show: bool = False,
    policy: str | None = None,
    rule_prior: float = 0.,
    rule_source: str = "linear",
    rule_controller: str = "greedy",
    rule_as_feature: bool = False,
) -> dict[str, str]:
    """输出 ``trajectory.png`` 和可选 ``episode.gif``，返回文件绝对路径。

    records 应包含 t=0 和每个 step 后的状态。只有 Oracle 显示浅橙色
    完整真实路线；DQN 只显示已走过的路线，以及 car_prediction 中保存的
    学习预测（紫色虚线）。policy 标注 DQN、Oracle 或诊断脚本，缺失为 Unknown。
    """
    if not records:
        raise ValueError("records must include at least the initial state")

    # pyplot 延迟导入，使服务器/测试环境也可以直接生成图片。
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    uav = np.asarray([record["uav_pos"] for record in records], dtype=float)
    car = np.asarray([record["car_pos"] for record in records], dtype=float)
    contact = np.asarray([record["contact"] for record in records], dtype=bool)
    completed = [i for i, record in enumerate(records) if record["sensing_complete"]]
    completion_index = completed[0] if completed else None
    trajectory = np.asarray(car_trajectory, dtype=float)
    show_full_route = policy in ("oracle", "oracle_heuristic")
    predictions = []
    for record in records:
        points = record.get("car_prediction")
        points = np.asarray([] if points is None else points, dtype=float)
        if points.size == 0:
            points = np.empty((0, 2))
        elif points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("car_prediction must contain finite (x, y) points")
        predictions.append(points)
    has_predictions = any(len(points) for points in predictions)

    blue, orange, green = "#2463CC", "#D98216", "#1C9469"
    purple = "#8753B7"
    fig = plt.figure(figsize=(10.4, 7.7), facecolor="#FAFBFD")
    layout = fig.add_gridspec(
        1, 2, width_ratios=(4.8, 1.65), left=0.07, right=0.98,
        bottom=0.09, top=0.85, wspace=0.11,
    )
    ax = fig.add_subplot(layout[0])
    panel = fig.add_subplot(layout[1])
    panel.axis("off")
    continuous = config.motion_model == "continuous"
    title = (f"Continuous flight  |  {(config.grid_size - 1) * config.meters_per_cell:g} m square"
             if continuous else f"{config.grid_size} x {config.grid_size} GridWorld")
    fig.suptitle(
        f"{title}  |  UAV sensing mission",
        x=0.07, y=0.96, ha="left", fontsize=16, fontweight="bold", color="#192D45",
    )
    if show_full_route:
        information_label = "Full vehicle route known  /  No obstacles  /  Eight-direction UAV"
    elif policy in ("dqn", "ppo", "predictive", "greedy_pursuit"):
        information_label = f"Vehicle reports delayed {config.observation_delay} steps  /  Simulation replay"
        if "has_observation" in records[0]:
            information_label += "  /  Car goal hidden from policy"
    else:
        information_label = "Recorded vehicle history  /  No obstacles  /  Eight-direction UAV"
    fig.text(
        0.07, 0.915, information_label,
        fontsize=10, color="#657386",
    )
    label = policy_label(policy)
    if policy == "dqn" and rule_prior:
        label = f"DQN + {rule_source} {rule_controller} prior ({rule_prior:g})"
    if rule_as_feature:
        label += f" + {rule_controller} action input"
    if config.auto_return:
        label += " + automatic return"
    fig.text(
        0.07, 0.883, f"Policy: {label}",
        fontsize=10, fontweight="bold", color="#AC4260" if label.startswith("DIAGNOSTIC") else "#34465C",
    )

    ax.set_facecolor("#F4F7FB")
    ax.set_xlim(-1, config.grid_size)
    ax.set_ylim(-1, config.grid_size)
    ax.set_aspect("equal")
    major_ticks = np.unique(np.r_[np.arange(0, config.grid_size, 5), config.grid_size - 1])
    ax.set_xticks(major_ticks)
    ax.set_yticks(major_ticks)
    ax.set_xticks(np.arange(config.grid_size), minor=True)
    ax.set_yticks(np.arange(config.grid_size), minor=True)
    ax.grid(which="major", color="#D8E0EA", linewidth=0.65)
    ax.grid(which="minor", color="#E8EDF3", linewidth=0.35)
    ax.tick_params(which="both", labelsize=8, colors="#64748B")
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("x (cells)", color="#64748B", fontsize=9)
    ax.set_ylabel("y (cells)", color="#64748B", fontsize=9)
    roads = config.car_route == "roads"
    if roads:
        from matplotlib.patches import Rectangle
        from .roads import ROAD_WIDTH_M, road_axes

        scale = config.meters_per_cell
        axes = np.asarray(road_axes((config.grid_size - 1) * scale)) / scale
        w = ROAD_WIDTH_M / scale
        lo, span = axes[0] - w / 2, axes[-1] - axes[0] + w
        ax.grid(False, which="both")
        ax.set_facecolor("#EFF5EE")
        for p in axes:
            for xy, width, height in [((lo, p - w/2), span, w), ((p - w/2, lo), w, span)]:
                ax.add_patch(Rectangle(xy, width, height, color="#CDD7E0", lw=0, zorder=0))
            ax.plot([axes[0], axes[-1]], [p, p], "--", lw=1, color="white", zorder=1)
            ax.plot([p, p], [axes[0], axes[-1]], "--", lw=1, color="white", zorder=1)
        ax.xaxis.set_major_formatter(lambda x, _: f"{x * scale:g}")
        ax.yaxis.set_major_formatter(lambda y, _: f"{y * scale:g}")
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
    for spine in ax.spines.values():
        spine.set_color("#CFD8E5")

    if show_full_route:
        ax.plot(
            trajectory[:, 0], trajectory[:, 1], "--", color=orange,
            alpha=0.28, linewidth=2.2, zorder=2,
        )
    ax.scatter(*config.uav_start, s=120, color=green, edgecolors="white", zorder=7)
    ax.scatter(
        *config.uav_goal, s=175, color="#AC4260", marker="*",
        edgecolors="white", linewidths=0.8, zorder=7,
    )
    destination = ax.scatter(
        *car_goal, s=95, marker="D", facecolors="none", edgecolors="#995D18",
        linewidths=1.5, zorder=6,
    )
    # 两个 UAV 端点的标签向图内偏移，避免右上角被裁切。
    ax.annotate(
        "START", config.uav_start, xytext=(8, 9), textcoords="offset points",
        fontsize=8, color=green, fontweight="bold", zorder=8,
    )
    ax.annotate(
        "STOP", config.uav_goal, xytext=(-8, -15), textcoords="offset points",
        ha="right", fontsize=8, color="#AC4260", fontweight="bold", zorder=8,
    )

    car_line, = ax.plot([], [], color=orange, linewidth=1.8, alpha=0.9, zorder=3)
    forecast_line, = ax.plot([], [], "--", color=purple, linewidth=2.0, alpha=0.9, zorder=4)
    uav_line, = ax.plot([], [], color=blue, linewidth=2.0, zorder=4)
    contacts = ax.scatter([], [], s=22, color=green, alpha=0.9, zorder=5)
    sensing_finished = ax.scatter(
        [], [], s=110, marker="o", facecolors="none", edgecolors=green,
        linewidths=2, zorder=6,
    )
    uav_marker, = ax.plot(
        [], [], marker="^", markersize=10, color=blue,
        markeredgecolor="white", markeredgewidth=0.8, linestyle="none", zorder=9,
    )
    car_marker, = ax.plot(
        [], [], marker="s", markersize=8, color=orange,
        markeredgecolor="white", markeredgewidth=0.8, linestyle="none", zorder=8,
    )
    sensing_circle = Circle(
        tuple(uav[0]), config.sensing_radius, facecolor=blue, edgecolor=blue,
        alpha=0.12, linewidth=1.5, zorder=3,
    )
    ax.add_patch(sensing_circle)

    panel.text(0, 0.98, "MISSION STATUS", fontsize=10, fontweight="bold", color="#64748B")
    phase_text = panel.text(0, 0.915, "", fontsize=15, fontweight="bold", color=blue)
    status_text = panel.text(
        0, 0.85, "", va="top", fontsize=10, color="#34465C", linespacing=1.65,
    )
    legend_handles = [
        Line2D([], [], color=blue, linewidth=2, label="UAV path"),
        Line2D([], [], color=orange, linewidth=2, label="Car path so far"),
        Line2D([], [], color=green, marker="o", markersize=5, linestyle="none", label="Sensing contact"),
        Line2D([], [], color=green, marker="o", fillstyle="none", markersize=8, linestyle="none", label="Sensing finished"),
        Line2D([], [], color="#995D18", marker="D", fillstyle="none", linestyle="none", label="Car destination"),
    ]
    if show_full_route:
        legend_handles.insert(2, Line2D([], [], color=orange, alpha=0.35, linestyle="--", label="Full car route"))
    if has_predictions:
        legend_handles.insert(2, Line2D([], [], color=purple, linewidth=2, linestyle="--", label="Vehicle forecast"))
    panel.legend(
        handles=legend_handles, loc="lower left", bbox_to_anchor=(-0.05, 0.13),
        frameon=False, fontsize=9, handlelength=2.4, labelspacing=1.1,
    )
    parameters = (f"Car cruise: {config.car_speed:g} m/s\nUAV limit: {config.uav_max_speed:g} m/s\n"
                  f"1 cell = {config.meters_per_cell:g} m   /   step = {config.decision_dt:g} s"
                  if continuous else f"Car: 1 cell / {config.car_move_every} steps\n"
                  "UAV grid step: 1 or 2\nCircle: sensing radius")
    panel.text(
        0, 0.045, parameters,
        fontsize=8.5, color="#64748B", linespacing=1.5,
    )

    def update(index: int):
        record = records[index]
        if continuous:
            destination.set_offsets([record["car_goal"]])
        uav_line.set_data(uav[: index + 1, 0], uav[: index + 1, 1])
        car_line.set_data(car[: index + 1, 0], car[: index + 1, 1])
        if len(predictions[index]):
            # 预测线不从不可见的真实当前车位出发。
            forecast = predictions[index]
            forecast_line.set_data(forecast[:, 0], forecast[:, 1])
        else:
            forecast_line.set_data([], [])
        uav_marker.set_data([uav[index, 0]], [uav[index, 1]])
        car_marker.set_data([car[index, 0]], [car[index, 1]])
        contacts.set_offsets(uav[: index + 1][contact[: index + 1]])
        if completion_index is not None and completion_index <= index:
            sensing_finished.set_offsets(uav[completion_index : completion_index + 1])
        else:
            sensing_finished.set_offsets(np.empty((0, 2)))
        sensing_circle.center = tuple(uav[index])
        sensing_circle.set_color(green if record["contact"] else blue)

        if record["success"]:
            phase, color = "SUCCESS", green
        elif record.get("sensing_failed") and (
            record.get("uav_reached_goal") or record.get("phase") == "failed"
        ):
            phase, color = "SENSING FAILED", "#AC4260"
        elif index == len(records) - 1 and record["time"] >= config.max_steps:
            phase, color = "TIME LIMIT", "#AC4260"
        elif record.get("sensing_failed"):
            phase, color = "Failed: to goal", "#AC4260"
        elif record["sensing_complete"]:
            phase, color = "To destination", blue
        elif record["sensing_progress"]:
            phase, color = "Collecting data", green
        else:
            phase, color = "Intercepting", blue
        phase_text.set_text(phase)
        phase_text.set_color(color)
        ux, uy = record["uav_pos"]
        cx, cy = record["car_pos"]
        radius = f"{config.sensing_radius:g} cells"
        if roads:
            ux, uy, cx, cy = (v * scale for v in (ux, uy, cx, cy))
            radius = f"{config.sensing_radius * scale:g} m"
        decimals = 2 if continuous else 0
        speed = (f"UAV speed  {record['uav_speed']:.2f} m/s" if continuous
                 else f"Grid step  {record['uav_speed']}")
        step = f"Step       {record['time']} / {config.max_steps}"
        distance = f"Distance  {record['travel_distance']:.1f} cells"
        if continuous:
            step = f"Time       {record['elapsed_s']:.1f} s  /  step {record['time']}"
            distance = f"Distance  {record['travel_distance'] * config.meters_per_cell:.1f} m"
        progress = (f"{record['sensing_seconds']:.2f} / {config.sensing_steps * config.decision_dt:g} s"
                    if continuous else f"{record['sensing_progress']} / {config.sensing_steps}")
        mode = "Consecutive" if config.sensing_mode == "consecutive" else "Cumulative"
        sensing_status = "FAILED (car arrived)" if record.get("sensing_failed") else f"{mode} sensing"
        status_text.set_text(
            f"{step}\n"
            f"UAV       ({ux:.{decimals}f}, {uy:.{decimals}f})\n"
            f"Car truth ({cx:.{decimals}f}, {cy:.{decimals}f})\n"
            f"{speed}\n"
            f"{distance}\n\n"
            f"Sensing   {progress}\n"
            f"Radius     {radius}\n"
            f"{sensing_status}"
        )
        return uav_line, car_line, forecast_line, contacts, sensing_finished, uav_marker, car_marker, sensing_circle, phase_text, status_text

    paths: dict[str, str] = {}
    try:
        update(len(records) - 1)
        png_path = output_dir / "trajectory.png"
        fig.savefig(png_path, dpi=160, facecolor=fig.get_facecolor())
        paths["trajectory"] = str(png_path)
        if continuous and len(records) > 1 and all(r.get("action") is not None for r in records[1:]):
            motion_path = output_dir / "motion.png"
            save_motion_plot(config, records, motion_path)
            paths["motion"] = str(motion_path)
        animation = None
        if save_gif or show:
            # 尾帧保留一秒，方便看清是否完成采集并抵达终点。
            fps = min(50, max(1, round(1 / config.decision_dt))) if continuous else 12
            frames = [*range(len(records)), *([len(records) - 1] * fps)]
            animation = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
        if save_gif:
            gif_path = output_dir / "episode.gif"
            animation.save(gif_path, writer=PillowWriter(fps=fps), dpi=100)
            paths["animation"] = str(gif_path)
        if show:
            plt.show()
    finally:
        plt.close(fig)
    return paths


def main() -> None:
    """读取主程序保存的轨迹 JSON，不加载模型或导入 PyTorch。"""
    import argparse
    import json

    from .config import EnvConfig

    parser = argparse.ArgumentParser(description="Render a saved UAV episode without loading a model.")
    parser.add_argument("--episode", type=Path, required=True, help="Path to episode.json")
    parser.add_argument("--no-gif", action="store_true", help="Save only the trajectory PNG")
    parser.add_argument("--show", action="store_true", help="Also open an animation window")
    args = parser.parse_args()
    episode_path = args.episode.resolve()
    episode = json.loads(episode_path.read_text(encoding="utf-8"))
    env_values = dict(episode["config"])
    env_values.pop("car_spawn_region", None)  # 旧版回放保存过该字段，现已不再使用
    summary = episode.get("summary", {})
    paths = render_episode(
        EnvConfig(**env_values),
        np.asarray(episode["car_trajectory"]),
        tuple(episode["car_goal"]),
        episode["records"],
        episode_path.parent,
        save_gif=not args.no_gif,
        show=args.show,
        policy=summary.get("policy"),
        rule_prior=summary.get("rule_prior", 0.),
        rule_source=summary.get("rule_source", "linear"),
        rule_controller=summary.get("rule_controller", "greedy"),
        rule_as_feature=summary.get("rule_as_feature", False),
    )
    for kind, path in paths.items():
        print(f"{kind}: {path}")


if __name__ == "__main__":
    main()
