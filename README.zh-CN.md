# 动态目标跟踪与感知的无人机路径规划

[English](README.md) | **简体中文**

无人机根据延迟收到的车辆位置报告寻找目标，在感知范围内持续采集数据，随后飞到终点。项目支持原有的格点实验和带转向、加速、制动约束的连续运动仿真。

## 快速运行

使用 Python 3.10 或更高版本，在仓库根目录执行以下命令。这个示例采用能读取完整路线的 Oracle 控制器，用于检查车辆轨迹和无人机运动，无需预训练权重或 Unreal。

```powershell
python -m pip install -r requirements.txt
python demo.py --policy oracle --car-route roads --seed 3000010 --output-dir outputs/roads_demo
```

打开 `outputs/roads_demo/episode.gif` 查看动画。加上 `--no-gif` 可以跳过动画渲染，只生成轨迹图、速度与转向响应图和逐步记录。

下图展示同一路线上的 **Double DQN 与预测会合先验**。车辆报告延迟 0.6 秒，蓝线为无人机轨迹，橙线为车辆轨迹，绿点标记感知接触。[查看速度与转向响应](results/roads/motion.png)

![无人机在 245 米路网上追踪车辆、采集数据并飞向终点](results/roads/trajectory.png)

## 245 米道路场景与建议动作

| 场景 | 启用方式 | 默认采集条件 |
|---|---|---|
| 50 × 50 格点 | `--motion-model grid`，默认模式 | 半径 2 格内连续 5 步 |
| 49 米固定起终点或随机环线 | `--motion-model continuous` 搭配 `--car-route fixed` 或 `random` | 半径 2 米内连续 1 秒 |
| 245 米随机道路 | `--car-route roads` | 半径 2 米内连续 2 秒 |

`--car-route roads` 自动启用连续运动。地图有 50 个坐标刻度，间隔 5 米，实际边长为 245 米。[道路生成器](uav_demo/roads.py) 在 5 条横路与 5 条纵路上生成 25 个节点，其中 9 个为四向交叉口。道路宽 8 米。车辆从靠近 UAV 的随机路段出发，在前方路口选择相隔 2 至 4 个街区的可达目的地。若最短路线有多个可选方向，就随机选择一个。车辆过弯前减速，通过目的地后换下一站，策略看不到目的地。该路网只约束车辆，未加入信号灯、其他车辆、建筑或 Unreal 道路资产。

| 条件 | 默认值 | 调整方法 |
|---|---|---|
| 决策周期 | 0.2 秒 | `--decision-dt` |
| 采集时间 | 连续 2 秒，共 10 步 | `--sensing-steps 15` 延长到 3 秒 |
| 采集半径 | 2 米，即 0.4 格 | `--sensing-radius` 以格为单位 |
| 任务上限 | 90 秒，共 450 步 | `--max-steps`。从左下到右上直线约 346 米，以 10 m/s 飞行至少需要 34.6 秒 |

### 建议动作如何进入策略

- `--rule-source linear` 使用已收到的报告和线性外推，`predictor` 复用所选预测器，`oracle` 读取未来真值，仅供对照。
- `--rule-controller greedy` 追下一步预测位置。连续模式会考虑相对速度和制动距离。`--rule-controller intercept` 使用[预测会合控制器](uav_demo/predictive_planner.py)，连续模式默认向前看 30 步（6 秒），按可达距离选择会合点，每次重新计算。
- `--rule-as-feature` 在 DQN 或 PPO 的网络输入中附加 17 维 one-hot 建议动作。`--rule-prior 0.5` 给 Double DQN 的非建议动作减 0.5 分，在动作选择与下一状态估值中都生效。两项可独立使用，也可以一起启用。[实现](uav_demo/agent.py)。
- 启用建议的 DQN 或 PPO 在 `demo.py` 的每步记录中同时保存 `suggested_action` 和 `action`。计算建议采纳率时应单列自动返程阶段，该阶段掩码只允许一个动作。

### 复现短训练与配对测试

```powershell
foreach ($mode in "prior", "feature") {
    foreach ($rule in "greedy", "intercept") {
        $dir = "outputs/roads_comparison/${mode}_${rule}"
        $flags = if ($mode -eq "prior") { @("--rule-prior", "0.5") } else { @("--rule-as-feature") }
        python train.py --car-route roads --prediction-model-type linear --observation-delay 3 --auto-return --reward-v2 --movement-penalty 0 --rule-controller $rule @flags --total-steps 4096 --eval-every-steps 2048 --epsilon-decay-steps 2800 --learning-starts 200 --eval-episodes 5 --test-episodes 50 --seed 42 --log-every 10 --output-dir $dir
        python evaluate.py --checkpoint "$dir/best_model.pt" --episodes 50 --output-dir "$dir/eval"
    }
}
$model = "outputs/roads_comparison/prior_intercept/best_model.pt"
python evaluate.py --policy extrapolate --checkpoint $model --episodes 50 --output-dir outputs/roads_comparison/greedy_only
python evaluate.py --policy predictive --checkpoint $model --episodes 50 --output-dir outputs/roads_comparison/intercept_only
python demo.py --checkpoint $model --seed 3000010 --output-dir outputs/roads_comparison/replay
```

测试种子为 3000000–3000049，报告延迟 0.6 秒，自动返程，失败按 90 秒计。直接运行两种控制器时，权重文件只提供环境、测试范围及线性预测器。各组用同一批测试路线。这里只用了一个训练种子和 4,096 个训练步，结果用于检查接入效果。

| 决策方式 | Greedy 成功数和平均用时 | Intercept 成功数和平均用时 |
|---|---:|---:|
| 直接运行控制器 | 50/50，42.800 秒 | 50/50，42.928 秒 |
| Double DQN，建议只作 Q 值先验 | 50/50，45.592 秒 | 49/50，50.616 秒 |
| Double DQN，建议只作输入特征 | 0/50，90 秒 | 0/50，90 秒 |

[逐路线测试数据](results/roads/paired_routes.csv) 包含六组实验的成功标记、任务用时和采集完成时刻。采集未完成时该时刻留空。输入特征组在本次训练预算下未完成任务，更长训练的效果仍需验证。

### 相关工作

- Reddy 等的 [Shared Autonomy via Deep Reinforcement Learning，第 IV-C 节](https://arxiv.org/pdf/1802.01744#page=4) 将操作者动作与观测一起送入网络。[作者的 LunarLander 实验](https://github.com/rddy/deepassist/blob/master/1.0-lunarlander-sim.ipynb) 包括手写规则 `sensor_pilot_policy`，可查找 `onehot_encode(pilot_action)` 查看拼接方式。
- Bianchi 等的 [Heuristically Accelerated Reinforcement Learning，第 4 页](https://fei.edu.br/~rbianchi/publications/ecai2012031.pdf#page=4) 讨论用启发式分数影响选动作。Li 等的 [Residual Q-Learning，式 5e 和 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/c2e4cebba2fdb3dac7d2022421062765-Paper-Conference.pdf#page=3) 在策略和估值中结合先验策略的对数概率。该文使用最大熵方法，FYP 用固定偏置和 Double DQN。
- 路口的左转、直行和右转可以分别建模，参考 [MultiPath](https://arxiv.org/abs/1910.05449) 的多条候选轨迹及概率。可进一步研究不同报告延迟下，哪个动作最可能让 UAV 连续保持 2 秒接触。当前实验采用线性预测。

## 连续运动与转弯惯性

训练或运行 Oracle 时加 `--motion-model continuous`。原有 A–E 实验和旧权重仍用默认的 `grid`。两种模式的动作含义、观测和任务用时不同，切换后要重新训练。连续模式的本地仿真只依赖本项目的 Python 环境。

以下示例和参数表适用于 49 米场景。道路场景的距离和采集条件见上表。

```powershell
python demo.py --policy oracle --motion-model continuous --car-route fixed --seed 3000000 --output-dir outputs/continuous_reference/fixed
```

打开 `episode.gif` 看会合和返程，`trajectory.png` 看整条路径，`motion.png` 对照无人机东西、南北速度和车辆前轮转角。紫色虚线表示指令，实线表示响应。`episode.json` 保存逐决策记录，转角和车辆真值只供诊断使用。

| 想调整的效果 | 默认参数 | 实现 |
|---|---|---|
| 车辆路线 | `--car-route fixed` 从右下驶向左上，`random` 在随机环线上持续行驶 | [car_dynamics.py](uav_demo/car_dynamics.py) 用种子生成 Bézier 引导线或逐象限改变半径的环线，车辆用纯追踪法跟踪前视点。环线未模拟道路和路口 |
| 车辆加速、停车 | `--car-speed 5 --car-accel 3 --car-brake 5` | 速度单位为 m/s，加减速度单位为 m/s²。固定路线预留刹车距离，随机路线经过航点后继续行驶 |
| 车身转弯 | `--wheelbase 2.45 --max-steer-deg 40 --steer-rate-deg 100 --steer-tau 0.2` | 运动学自行车模型按前轮角积分圆弧。减小每秒最大转角或增大响应时间常数会延缓转向。未模拟轮胎侧滑 |
| 无人机转弯、刹车 | `--uav-max-speed 10 --uav-accel 8 --uav-tau 0.4` | [dynamics.py](uav_demo/dynamics.py) 将 17 个动作映射为制动、八方向半速或全速。定高平飞，按速度误差的一阶响应更新速度，限制合加速度。减小加速度上限会增加转弯和制动距离 |
| 时钟和量纲 | `--meters-per-cell 1 --decision-dt 0.2 --physics-substeps 10` | 每格 1 m，每 0.2 s 决策一次，每 0.02 s 计算一次运动。坐标和半径以格计，默认边长 49 m |
| 采集和到站 | `--sensing-radius 2 --sensing-steps 5 --goal-radius 0.6 --stop-speed 0.25` | [environment.py](uav_demo/environment.py) 按每个子步内相对轨迹进入感知圆的时间计分。默认连续采满 1 s，飞到终点 0.6 格以内且速度不超过 0.25 m/s 才算到达 |

### 复现连续模式的对照实验

下面用 120 局训练 Double DQN，延迟 3 步即 0.6 s。策略能看到自己的速度向量和已送达的车辆报告。线性外推规则先验权重为 0.5，采集后由同一个控制器自动飞到终点。

```powershell
python train.py --motion-model continuous --car-route random --prediction-model-type linear --observation-delay 3 --auto-return --reward-v2 --movement-penalty 0 --rule-prior 0.5 --episodes 120 --epsilon-decay-steps 8000 --learning-starts 500 --eval-every 20 --eval-episodes 10 --test-episodes 50 --log-every 20 --output-dir outputs/continuous_reference/dqn
$model = "outputs/continuous_reference/dqn/best_model.pt"
python evaluate.py --checkpoint $model --episodes 50 --output-dir outputs/continuous_reference/eval
python evaluate.py --policy extrapolate --checkpoint $model --episodes 50 --output-dir outputs/continuous_reference/extrapolate
python demo.py --checkpoint $model --seed 3000000 --output-dir outputs/continuous_reference/replay
```

`extrapolate` 从权重文件读取环境配置和测试范围，动作只按最近的报告外推。两组都使用种子 `3000000–3000049`。一次本地运行中，两组都完成 50/50 局，平均任务用时分别为 11.252 s 和 11.632 s，平均采集完成时刻分别为 4.748 s 和 4.580 s。这组结果只覆盖一个训练种子和一种环线路线分布。

连续模式可用 DQN、PPO、线性外推、VAR、坐标 RNN/LSTM/GRU/TCN 和 Oracle。四方向分类器、旧版 MLP 和目的地滤波依赖格点运动。`car_move_every` 和格点转向概率只影响格点模式。需要接入 Unreal 时见 [ProjectAirSim 接入说明](deploy/README.md)。

## 已实现的功能

- **环境：**50×50 网格，悬停及八方向两档步长共 17 个无人机动作；支持延迟车辆报告、固定/随机路线、连续/累计采集，以及采集后自动返航。
- **预测器：**linear、VAR、坐标 RNN/LSTM/GRU/TCN、方向概率 RNN/LSTM/GRU/TCN、目的地推断和 Oracle 诊断；保留原有 MLP 与启发式接口。
- **独立配置：**预测器、概率选点和控制器分别设置。`mode` 选单格概率最大的位置，`disk` 选感知半径内总概率最大的中心；逐步追踪取下一步目标，`PredictivePlanner` 用多步预测选择会合点并提前到达等待；直接追最新报告车位作为基线。
- **强化学习：**Double DQN 和 PPO 共用 `ObservationAgent`。DQN 默认三层 128、LeakyReLU；PPO 保留三层 64、tanh。支持按环境步数训练、验证选模和独立测试种子。
- **评估与部署：**逐路线任务指标、预测误差、感知半径命中率、JSON 回放、PNG/GIF 可视化，以及 `deploy/policy.py` 的权重加载和策略推理。

## A–E 实验成果

原格点实验的延迟为 **6、8、12 步**，每个条件复用 **200 条测试路线**，神经网络使用 **3 个训练种子**。E 组共完成 **54 次 Double DQN 训练**，每次 **600,000 环境步**，随后独立测试 **10,800 回合**。

下列表格统一为 **平均任务完成步数（任务成功率）**，失败计 150 步。任务成功要求连续采集 5 步并抵达无人机终点。各组采用随机车辆路线、感知半径 2、自动返航和测试种子 `3000000–3000199`。

神经预测器使用 800 条训练路线、100 条验证路线和 100 条内部留出路线，训练 50 轮，初始化种子为 0、1、2。概率预测每次抽样 2,000 条轨迹，抽样种子固定为 0。神经方法的结果为三个模型在同一批 200 条测试路线上的平均值。普通方法使用已收到的延迟报告；Oracle 使用真实未来车位，单列展示。目的地推断在拟合阶段使用目的地标签，推理时根据延迟报告估计目的地。

### A：只替换方向概率网络

固定方向预测任务、disk 选点和逐步追踪，比较参数量约 7.6–7.7 万的 RNN、LSTM、GRU 和 TCN。

| 方法 | d=6 | d=8 | d=12 |
|---|---:|---:|---:|
| RNN | 60.1 (98.7%) | 74.3 (92.7%) | 106.8 (62.8%) |
| LSTM | 60.7 (98.2%) | 74.7 (93.3%) | 106.6 (64.8%) |
| GRU | 60.4 (98.2%) | 73.8 (93.2%) | 108.9 (61.7%) |
| TCN | 60.5 (98.3%) | 75.1 (92.5%) | 104.9 (66.5%) |

四种网络的任务表现接近。d=12 时，TCN 的平均步数最低，为 104.9 步，成功率最高，为 66.5%。本轮中，替换网络带来的差异小于 B 组选点方式的收益。[配置及配对结果](results/group_a/REPORT.md)。

### B：坐标预测、方向概率与感知半径选点

| 方法 | d=6 | d=8 | d=12 |
|---|---:|---:|---:|
| 线性预测 | 81.4 (86.0%) | 106.9 (62.5%) | 132.9 (29.5%) |
| 坐标 LSTM | 102.6 (62.8%) | 118.7 (43.3%) | 137.2 (18.5%) |
| 方向 LSTM + mode | 69.7 (93.2%) | 89.1 (81.3%) | 117.0 (49.7%) |
| 方向 LSTM + disk | 60.7 (98.2%) | 74.7 (93.3%) | 106.6 (64.8%) |

方向概率预测在本轮任务中优于坐标 LSTM。对**同一批预测样本**，将 mode 改为 disk 后，三个延迟的平均步数分别减少 **8.95、14.48、10.39 步**，成功率提高 **5.00、12.00、15.17 个百分点**。按传感器能覆盖的区域选目标，使概率预测更直接地服务于采集任务。[完整对照](results/group_b/REPORT.md)。

### C：固定逐步追踪，比较车辆预测器

| 方法 | d=6 | d=8 | d=12 |
|---|---:|---:|---:|
| 直接追最新报告 | 141.4 (13.5%) | 143.0 (10.5%) | 149.2 (1.5%) |
| 线性预测 | 81.4 (86.0%) | 106.9 (62.5%) | 132.9 (29.5%) |
| VAR | 114.2 (47.5%) | 130.6 (28.5%) | 145.0 (8.5%) |
| 坐标 RNN | 106.4 (57.2%) | 125.1 (32.7%) | 140.8 (13.8%) |
| 坐标 LSTM | 102.6 (62.8%) | 118.7 (43.3%) | 137.2 (18.5%) |
| 坐标 GRU | 101.5 (68.5%) | 116.0 (48.3%) | 136.3 (20.5%) |
| 坐标 TCN | 93.5 (73.5%) | 113.1 (50.7%) | 134.1 (23.8%) |
| 方向 LSTM + disk | 60.7 (98.2%) | 74.7 (93.3%) | 106.6 (64.8%) |
| 目的地推断 + disk | 60.3 (97.5%) | 73.2 (94.0%) | 103.5 (70.5%) |

方向 LSTM + disk 和目的地推断在纯规则对比中表现较好。坐标网络中 TCN 表现最好，线性预测也是有效的基线。预测质量同时记录位置误差和感知半径命中率：d=12 时，坐标 GRU 的误差为 6.24 格、半径命中率为 7.13%；方向 LSTM + disk 分别为 6.73 格和 24.54%。半径命中率有助于解释两者 20.5% 和 64.8% 的任务成功率。

**Oracle 诊断：**提供真实下一步车位、使用同一逐步追踪器时，三个延迟的任务成功率均为 100%，平均步数为 37.6 / 40.0 / 45.0。[预测器结果与指标](results/group_c/REPORT.md)。

### D：同一预测下，逐步追踪与提前会合

两个控制器共用当前至未来 34 步的同一份预测。逐步追踪取 t+1；原有会合规划器利用整段预测选择会合点，保留提前到达和等待逻辑。

| 方法 | d=6 | d=8 | d=12 |
|---|---:|---:|---:|
| 线性预测 / 逐步追踪 | 81.4 (86.0%) | 106.9 (62.5%) | 132.9 (29.5%) |
| 线性预测 / 提前会合 | 76.8 (91.0%) | 98.4 (72.0%) | 130.4 (34.5%) |
| 坐标 LSTM / 逐步追踪 | 102.6 (62.8%) | 118.7 (43.3%) | 137.2 (18.5%) |
| 坐标 LSTM / 提前会合 | 126.4 (35.8%) | 134.0 (24.8%) | 140.3 (15.8%) |
| 方向 LSTM + disk / 逐步追踪 | 60.7 (98.2%) | 74.7 (93.3%) | 106.6 (64.8%) |
| 方向 LSTM + disk / 提前会合 | 102.4 (70.3%) | 112.1 (58.3%) | 124.8 (41.5%) |

线性预测下，提前会合使平均步数减少 **4.63 / 8.55 / 2.49 步**，成功率提高 **5.0 / 9.5 / 5.0 个百分点**。两个 LSTM 版本则均由逐步追踪取得更短完成时间和更高成功率。这组结果给出了实际搭配依据：线性预测适合配合原会合规划器，本轮 LSTM 预测更适合下一步追踪。[逐路线配对与回放](results/group_d/REPORT.md)。

### E：Double DQN 的预测输入与规则先验

固定 linear、逐步追踪规则、三层 128 的 LeakyReLU 网络，每个种子训练 600,000 环境步。每 10,000 步在 50 条验证路线上评估，选出最佳权重后独立测试。

| 条件 | 网络预测时距 | 规则动作入网 | 规则先验 | 输入维度 |
|---|---|---|---:|---:|
| E1 | 无 | 否 | 0 | 18 |
| E2 | (1,) | 否 | 0 | 20 |
| E3 | (1,) | 是 | 0 | 37 |
| E4 | (1,) | 是 | 0.1 | 37 |
| E5 | (1,) | 否 | 0.1 | 20 |
| E3_h3 | (4,8,12) | 是 | 0 | 41 |

| 方法 | d=6 | d=8 | d=12 |
|---|---:|---:|---:|
| E1 基础输入 | 60.2 (87.2%) | 87.8 (58.8%) | 115.2 (37.0%) |
| E2 加预测点 | 46.7 (96.8%) | 51.0 (94.8%) | 81.7 (72.3%) |
| E3 再加规则动作 | 43.6 (99.0%) | 51.6 (95.5%) | 74.9 (82.0%) |
| E4 E3 加先验 0.1 | 44.0 (99.5%) | 51.7 (96.5%) | 71.4 (86.3%) |
| E5 E2 加先验 0.1 | 43.0 (98.2%) | 52.5 (96.3%) | 74.2 (81.0%) |
| E3_h3 E3 改为时距 (4,8,12) | 44.0 (98.3%) | 52.9 (96.3%) | 72.2 (83.3%) |

加入预测点（E2 对 E1）后，平均任务步数减少 **13.53 / 36.78 / 33.49 步**；继续加入规则动作，在 d=6、12 下进一步改善。相同输入下，E4 相比 E3 的规则先验收益最清楚地体现在**早期学习**：前 100,000 步的平均验证成功率分别提高 **16.20 / 20.87 / 13.53 个百分点**。最终 d=12 测试中，E4 与 E3 的任务成功率分别为 86.3% 和 82.0%，平均步数为 71.4 和 74.9。

d=12 时，E4 的采集成功率为 87.8%，成功采集回合平均在第 43.1 步完成采集；纯规则 linear 基线的完整任务成功率为 29.5%，平均任务步数为 132.9。这是完整策略的比较：规则等待首份报告，DQN 在首份报告前也可以利用训练学到的路线规律采取动作。

![Double DQN 验证学习曲线](results/group_e/validation_curves.png)

实线表示三个训练种子的均值，阴影表示种子间最小值到最大值。[E 组报告](results/group_e/REPORT.md) · [学习过程汇总](results/group_e/learning_summary.csv) · [训练记录](results/group_e/training_summary.csv)。

### 结果文件与统计口径

`results/group_a` 至 `results/group_e` 各目录提供 `summary.csv`、`paired_summary.csv`、`paired_routes.csv` 和实验报告，记录任务成功率、采集成功率、采集完成时刻、任务完成步数和逐路线配对差值。采集完成时刻对成功采集的回合取平均；任务步数统计全部回合。配对 95% 区间先在每条路线上平均模型种子的差值，再进行 10,000 次路线 bootstrap。

## 观测与权重接口

`ObservationAgent` 按以下顺序编码共用基础特征：

```text
uav_pos, uav_speed, uav_goal, car_pos, time, sensing_progress,
sensing_complete, sensing_failed, relative_car, relative_uav_goal,
car_move_phase, observation_age, has_observation
```

格点基础特征共 18 维。连续模式默认追加 `uav_velocity` 的两个水平分量，共 20 维。可选 `rule_action` 添加 17 维 one-hot，每个预测时距添加 2 维相对位置。A–E 实验中的 greedy 规则追 t+1，网络独立选择 `(1,)` 或 `(4,8,12)`。E5 将规则动作单独存入回放，用于 DQN 先验。

预测按报告时间对齐：当前第 20 步、最后报告第 12 步时，追第 21 步需要从报告时刻向前预测 9 步。每次运行记录特征顺序、维度、预测时距、规则来源/先验、隐藏层宽度、激活函数、训练步数及真实未来信息使用情况。

格点权重使用 DQN v9 或 PPO v2，连续权重使用 DQN v10 或 PPO v3。评估和回放会恢复模型保存的运动参数，切换运动模型时需要重新训练。[旧版权重兼容性记录](results/group_e/compatibility.json)

## 复现实验

先安装适合本机的 PyTorch，再从仓库根目录执行。B 组提供共用预测器权重；C 组提供 D、E 使用的参考路线结果。本轮神经预测器使用 RTX 5090 D 的 CUDA，DQN 使用 CPU。

```powershell
python -m pip install -r requirements.txt
$env:MKL_THREADING_LAYER='SEQUENTIAL'

python -m experiments.group_b
python -m experiments.summarize_group_b
python -m experiments.group_a
python -m experiments.summarize_group_a
python -m experiments.group_c
python -m experiments.summarize_group_c
python -m experiments.group_d
python -m experiments.summarize_groups_de d
python -m experiments.group_e --workers 3
python -m experiments.summarize_groups_de e
python -m experiments.plot_group_e
```


A、C、D、E 入口支持 `--smoke` 小规模运行。权重和训练日志保存在 `outputs/`，发布的结果表与回放保存在 `results/`。完成训练后，可评估并回放一份 E4 权重：

```powershell
python evaluate.py --policy dqn --checkpoint outputs/group_e/E4_d12_s0/best_model.pt --episodes 200 --output-dir outputs/e4_eval
python demo.py --policy dqn --checkpoint outputs/group_e/E4_d12_s0/best_model.pt --seed 3000000 --no-gif --output-dir outputs/e4_replay
python -m unittest discover -s tests -q
```


## 代码入口与已完成验证

| 入口 | 职责 |
|---|---|
| `uav_demo/environment.py`、`observation.py` | 环境、延迟报告与共用特征 |
| `uav_demo/roads.py`、`car_dynamics.py`、`dynamics.py` | 路网规划、车辆转向、无人机速度与制动 |
| `uav_demo/prediction.py`、`sequence_prediction.py` | 预测适配与坐标序列网络 |
| `uav_demo/predictive_planner.py` | 多步预测会合规划 |
| `uav_demo/agent.py`、`ppo.py` | Double DQN 与 PPO |
| `train.py`、`evaluate.py`、`demo.py` | 训练、独立评估与回放 |
| `experiments/group_a.py` 至 `group_e.py` | 五组配对实验协议 |
| `deploy/policy.py` | 部署加载与策略推理 |

E 组已完成 **153 项测试**、六份旧权重兼容性检查，以及全部 54 个模型首条测试路线的部署/评估动作与合法动作掩码一致性检查。DQN、PPO 的训练、验证选模、评估、回放和部署加载均已走通；A–E 聚焦预测器、规则和 DQN。[测试日志](results/group_e/tests.log) · [结果校验](results/group_e/verification.json) · [部署说明](deploy/README.md)。

早期实验独立保留：[32 路线整合实验](results/integration/REPORT.md)、[历史本地实验](README_LOCAL.md)、[原始项目计划](PROJECT_PLAN.md)。

2026 年 12 月 13 日运行 `python -m unittest discover -s tests -q`，**190 项测试全部通过**，覆盖道路轨迹、连续感知、建议动作及部署接口。

## 协作实验记录与队列

支持远程版本新增的 `--no-rule-action-input`：配置中的规则动作保留在回放特征里，用于规则先验，在网络前向时去掉对应的 17 列。它与 E5 的独立回放字段方式均可使用。先验将偏离规则的动作 Q 值减去 `rule_prior`，原始网络学习残差 Q。

[CPU 队列](experiments/jobs_table3_4k_cpu.txt)与 [GPU 队列](experiments/jobs_table3_4k_gpu.txt)保留表 3 的 4,000 局、三层 128 配置，由 [队列脚本](experiments/run_queue.sh)执行。评估默认使用 200 条测试路线；加载预测器时沿用保存的设备配置，CUDA 不可用时回退。

以下为双方先前记录的实验设置与结果；A–E 使用上文统一协议。

| 时间 | 完成人 | 设置 | 记录结果 |
|---|---|---|---|
| 10-22 | lhy | 50×50，车从固定角落出发，无延迟，1 个训练种子 | 100 条测试路线：DQN 与贪心追踪成功率都是 100%，平均 43.8 / 43.6 步 |
| 11-04 | lhy | 15×15，固定路线，延迟 3 步 | 100 条测试路线：DQN 成功率 95%，预测拦截规划器 59% |
| 11-09 至 11-11 | lhy | 实现 RNN / LSTM / GRU、TCN、VAR 预测器（均方误差训练） | 之后在随机路线上比较，都不如线性预测；方向 LSTM 由其 LSTM 和 MLP 方向分类器改来 |
| 11-05 至 11-24 | karnes | 随机路线，延迟 8 / 12 步，各 10 个种子，失败记 150 步 | 纯 DQN 100.8 / 122.4 步；规则 + 先验：线性预测 56.8 / 80.9，方向 LSTM 53.7 / 72.0，目的地推断 53.8 / 69.1 |
| 11-25 | karnes | 规则动作只用于先验、不进网络输入；延迟 6 / 8 / 12 步，3 个种子 | 训练 1500 局（即 `jobs_table3_4k_*.txt` 去掉 `--episodes 4000`）：方向 LSTM 比规则动作进输入时多 15.4 / 9.0 / 2.7 步。训练 4000 局：线性预测三个延迟都在 4 步以内；方向 LSTM d=6 种子 0 相同（43.9）。当时记录的表 3 重跑配置为 4000 局（`jobs_table3_4k_*.txt`） |
