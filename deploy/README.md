# 仿真平台接入说明

## 连续运动与 ProjectAirSim

先按 [连续训练示例](../README.zh-CN.md#连续运动与转弯惯性) 生成连续模式权重。从 FYP 根目录运行以下命令，先核对部署接口与训练环境的动作和掩码。此步无需安装模拟器。

```powershell
$model = "outputs/continuous_reference/dqn/best_model.pt"
python deploy/check.py --checkpoint $model --episodes 50
```

要接入 Unreal，将 ProjectAirSim 与 FYP 放在同一个父目录。用本地 SDK 校验 `Drone1` 和 `Rover1` 的联合场景。如果环境中已有 SDK，可跳过安装。

```powershell
python -m pip install -e ../ProjectAirSim/client/python/projectairsim
python -m deploy.continuous_airsim --checkpoint $model --prepare-only --output-dir outputs/continuous_reference/airsim
```

使用[道路场景](../README.zh-CN.md#复现短训练与配对测试)生成的权重时，将 `$model` 改为对应的 `best_model.pt`。脚本会读取权重中的地图比例和决策周期。道路场景需要覆盖 245 × 245 米的空地，车辆沿参考路线行驶，脚本不会在 Unreal 中创建道路或建筑。

启动带 ProjectAirSim 插件的 Unreal 场景并进入运行状态。确认地图中有足够大的平坦空地，再执行以下命令。脚本会加载联合场景，接管模拟器中的两台机器人，执行一次任务并保存回放。

```powershell
python -m deploy.continuous_airsim --checkpoint $model --seed 3000000 --origin -500 0 --altitude 10 --output-dir outputs/continuous_reference/airsim
python -m uav_demo.visualization --episode outputs/continuous_reference/airsim/episode.json
```

- `--origin` 是地图左下角的北、东坐标（米）。FYP 的 x 朝东、y 朝北，默认飞行高度对应 NED 的 z = −10 m。示例机器人配置从 `--config-dir` 读取，默认使用相邻 ProjectAirSim 仓库下的 `client/python/example_user_scripts/sim_config`。
- 时钟每次递进 1 ms，每个物理子步必须是整数毫秒。无人机接收定高速度指令，小车接收油门、前轮转向和刹车指令。控制器只把本地路线用作车辆参考，每个子步都用模拟器回读位置计分。车辆位置按训练延迟送给策略。
- 自行接入时，`ObservationBuilder.build(..., uav_velocity=(vx, vy))` 的速度单位为 m/s，位置和采集进度保留小数。`Policy.next_state` 给出本地模型预测，实际任务更新使用 `start_measured` 和 `step(..., measurements=...)`。
- 已离线检查 SDK 场景加载、指令参数、坐标变换和延迟计分。Unreal 联机效果仍需验证，尤其是地面高度、油门与转角响应、定高控制和时钟同步。下方的格点换算关系只适用于原模型。

## 原格点模型

训练好的策略：DQN + 匀速预测规则先验（b = 0.1）+ 简化奖励，随机车辆路线，采完自动返程。
每个延迟一个模型：`models/d4.pt`、`models/d6.pt`、`models/d8.pt`（各约 330 KB）。

## 需要的文件和环境

- 整个 `deploy/` 和 `uav_demo/` 文件夹（`policy.py` 会调用 `uav_demo` 里的特征计算、匀速预测规则和网络）。
- Python 3.10+，`numpy`、`torch`（CPU 即可，单步推理不到 1 ms）。

## 每一步怎么调用

```python
from deploy.policy import Policy, ObservationBuilder, ACTION_NAMES

policy = Policy(delay=6)                      # 选和仿真延迟一致的模型
builder = ObservationBuilder(policy.config)   # 每个回合新建一个

for t in range(150):
    # 1. 有车辆报告到达时登记：report_time 是“这个位置对应的时刻”，不是到达时刻
    builder.report(report_time, car_cell)
    # 2. 组装观测并决策
    obs = builder.build(t, uav_cell, uav_speed, sensing_progress, sensing_complete)
    action = policy.act(obs)                  # 0..16
    next_cell, next_speed = policy.next_state(obs, action)
    # 3. 仿真端让无人机在 1 s 内飞到 next_cell，再更新采集进度
```

`check.py` 是完整的可运行示例：把我们的训练环境当成仿真平台，只通过上面的接口喂数据，
并逐步核对动作和原评估代码完全一致（`python deploy/check.py --delay 6`，输出不一致步数为 0）。

## 坐标、时间和动作

| 项 | 约定 |
| --- | --- |
| 地图 | 50 × 50 格，坐标 `(x, y)` 为整数 0–49；1 格 = 5 m，+x 向东，+y 向北 |
| 时间 | 1 步 = 1 s；一回合最多 150 步 |
| 无人机 | 起点 `(0, 0)`，终点 `(49, 49)`（固定） |
| 动作 | 17 个：0 悬停；1–8 八个方向各走 1 格（5 m/s）；9–16 八个方向各走 2 格（10 m/s）。顺序见 `ACTION_NAMES` |
| 速度档 `uav_speed` | 上一步动作的档位（1 或 2），开始为 1；悬停时保持原档位不变 |
| 出界 | 掩码已屏蔽；`next_state` 对出界动作返回原位置 |
| 采集 | 无人机与车的欧氏距离 ≤ 2 格（10 m）记一次接触；连续 5 步完成，中途离开清零。由仿真端计算 `sensing_progress`（0–5）和 `sensing_complete` |
| 返程 | 采完后掩码只保留最短路径返程动作，`act` 会自动返回它 |

## 车辆报告

- 第 t 步收到的是车在第 t − d 步的位置（整数格坐标），d 必须等于模型的延迟（`policy.delay`）。
  第 d 步之前没有报告（`has_observation` 为 False），策略照常给出动作：匀速预测规则在这时悬停，
  学出来的策略通常会先往地图中部飞。
- `ObservationBuilder` 输出已到达的 `car_history=((报告时间, (x, y)), …)`，不再提供位移字段。报告时间是位置的测量时刻；在报告到达时调用 `report()`。
- 当前接口使用 checkpoint v9；仓库原有部署权重及参考结果属于旧接口，需重新训练并重新导出参考结果。
- 只能给延迟报告，**不能把车的真实位置传给策略**，否则就不是延迟场景了。

## 使用范围（超出要重新训练）

模型只在训练时的设定下有效：地图 50 × 50、1 格 = 5 m、1 步 = 1 s、车每步走 1 格（5 m/s）、
无人机 5 / 10 m/s、采集半径 10 m 连续 5 步、固定延迟 4 / 6 / 8 步。
仿真是连续坐标时，把位置四舍五入到格子再传入，把 `next_cell` 当成 1 s 后要到达的航点。
延迟不是 4 / 6 / 8 时，选最接近的模型会有一定偏差；需要准确结果请按新延迟重新训练
（命令见 `README_LOCAL.md`）。

## 仿真平台接入（Project AirSim 等）

- `SIM_SPEC.md`：仿真场景要对齐的全部设定和容易漏掉的细节。
- `routes/test_routes.json`：200 条测试路线的车辆轨迹和参考结果，用于回放对比（由 `export_routes.py` 生成）。
- `projectairsim_example.py`：Project AirSim 接入示例，主循环已写好；先用 `--backend grid` 确认与参考结果一致。

## 测试路线上的表现（`check.py`，200 条路线）

| 模型 | 成功率 | 平均完成时间（失败记 150 步） |
| --- | --- | --- |
| d4.pt | 100% | 39.7 步 |
| d6.pt | 99.0% | 46.5 步 |
| d8.pt | 96.5% | 53.4 步 |

每个延迟的三个训练种子中，取选模型路线（2000000–2000199）上表现最好的种子 0。
