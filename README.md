# UAV Path Planning for Dynamic Target Tracking and Sensing

**English** | [简体中文](README.zh-CN.md)

A UAV must find a moving car from delayed position reports, stay within sensing range long enough to collect data, then reach its destination. The simulator supports discrete GridWorld experiments and continuous flight with acceleration, braking and steering limits.

## Run the road demo

Use Python 3.10 or later. Run these commands from the repository root. The demo uses an Oracle controller with access to the full route and runs locally without trained weights or Unreal.

```powershell
python -m pip install -r requirements.txt
python demo.py --policy oracle --car-route roads --seed 3000010 --output-dir outputs/roads_demo
```

Open `outputs/roads_demo/episode.gif` for the replay. Use `--no-gif` for a faster run that saves `trajectory.png`, `motion.png` and `episode.json`.

The example below uses **Double DQN with an interception prior** on route `3000010`. The car follows the orange path, the UAV follows the blue path, and green dots mark contact. The policy receives reports 0.6 seconds late. [Velocity and steering response](results/roads/motion.png)

![UAV intercepting a car and collecting data on a 245 m road network](results/roads/trajectory.png)

## Motion models

| Scenario | Command-line options | Map and sensing requirements |
|---|---|---|
| GridWorld | `--motion-model grid` (default) | 50 × 50 cells, five consecutive steps within two cells |
| Continuous fixed endpoints or random loop | `--motion-model continuous --car-route fixed` or `random` | 49 m square, 1 s within 2 m |
| Continuous road network | `--car-route roads` | 245 m square, 2 s within 2 m, 90 s timeout |

The [road generator](uav_demo/roads.py) connects 25 junctions with 8 m wide roads. The car slows before turns and picks a new destination after reaching each one. Only the car follows roads. The [bicycle model](uav_demo/car_dynamics.py) limits steering angle and steering rate. The [UAV model](uav_demo/dynamics.py) tracks horizontal velocity commands at fixed altitude. Each 0.2 s decision spans ten physics substeps.

Continuous motion supports linear, VAR and coordinate RNN/LSTM/GRU/TCN forecasts. Direction classifiers and the goal filter depend on grid transitions. The [optional ProjectAirSim adapter](deploy/README.md) has been tested offline with the SDK. Live Unreal operation remains unverified.

## Suggested actions on roads

Choose a forecast with `--rule-source linear` or `predictor`. The `greedy` controller tracks the next predicted position. The `intercept` controller looks up to 30 steps ahead in continuous mode and replans each step. Use `--rule-as-feature` to give DQN or PPO a 17-way one-hot suggestion. Use `--rule-prior 0.5` to subtract 0.5 from other actions during Double DQN action selection and target estimation.

Train, evaluate and replay the example with PowerShell.

```powershell
$dir = "outputs/roads_comparison/prior_intercept"
python train.py --car-route roads --prediction-model-type linear --observation-delay 3 --auto-return --reward-v2 --movement-penalty 0 --rule-controller intercept --rule-prior 0.5 --total-steps 4096 --eval-every-steps 2048 --epsilon-decay-steps 2800 --learning-starts 200 --eval-episodes 5 --test-episodes 50 --seed 42 --output-dir $dir
python evaluate.py --checkpoint "$dir/best_model.pt" --episodes 50 --output-dir "$dir/eval"
python demo.py --checkpoint "$dir/best_model.pt" --seed 3000010 --output-dir "$dir/replay"
```

The pilot used one training seed, 4,096 environment steps per DQN run, linear forecasts and automatic return. Each cell reports successes and mean completion time over the same 50 routes. Failures count as 90 s. This short run leaves long-term learning performance open.

| Decision method | Greedy | Intercept |
|---|---:|---:|
| Controller alone | 50/50, 42.800 s | 50/50, 42.928 s |
| Double DQN with Q-value prior only | 50/50, 45.592 s | 49/50, 50.616 s |
| Double DQN with suggestion input only | 0/50, 90 s | 0/50, 90 s |

[Per-route results](results/roads/paired_routes.csv) · [All six runs and references](README.zh-CN.md#复现短训练与配对测试) · [Motion parameters](README.zh-CN.md#连续运动与转弯惯性)

## Implemented functionality

- **Environment:** 50×50 grid; 17 UAV actions (hover and eight directions at two step sizes); delayed vehicle reports; fixed/random routes; consecutive/cumulative sensing; automatic return after collection.
- **Predictors:** linear, VAR, coordinate RNN/LSTM/GRU/TCN, direction-probability RNN/LSTM/GRU/TCN, goal filtering, and Oracle diagnostics. Original MLP and heuristic interfaces are retained.
- **Independent choices:** prediction model, probability-to-target selection (`mode` or sensing-radius `disk`), and controller. Step tracking follows the next-step target; `PredictivePlanner` selects a rendezvous point from a multi-step forecast and supports early arrival and waiting. Direct pursuit of the latest report is the baseline.
- **Learning:** Double DQN and PPO share `ObservationAgent`. DQN defaults to three 128-unit hidden layers with LeakyReLU; PPO retains its three 64-unit layers and tanh. Training supports environment-step budgets, validation-based checkpoint selection, and separate test seeds.
- **Evaluation and deployment:** per-route metrics, forecast error and radius-hit rate, JSON replays, PNG/GIF visualization, and checkpoint-based deployment through `deploy/policy.py`.

## A–E experiment results

The original GridWorld experiments used delays of 6, 8 and 12 steps with 200 shared test routes per condition. Group E included 54 Double DQN training runs of 600,000 environment steps each and 10,800 test episodes.

All tables show **mean task completion steps (task success rate)**. Failure counts as 150 steps. Task success means collecting for five consecutive steps and reaching the UAV destination. The shared setting uses random vehicle routes, sensing radius 2, automatic return, and test seeds `3000000–3000199`.

Neural predictors train for 50 epochs on 800 routes, with 100 validation routes and 100 internal holdout routes; initialization seeds are 0, 1, and 2. Probability methods sample 2,000 trajectories with sampling seed 0. Neural results average the three trained models over the same 200 test routes. Ordinary methods use received delayed reports; Oracle is reported separately with true future positions. Goal filtering uses destination labels during fitting and infers destinations from delayed reports at inference.

### A — Direction-probability network architecture

RNN, LSTM, GRU, and TCN use the same prediction task, disk selection, and step controller, with approximately 76,000–77,000 parameters.

| Method | d=6 | d=8 | d=12 |
|---|---:|---:|---:|
| RNN | 60.1 (98.7%) | 74.3 (92.7%) | 106.8 (62.8%) |
| LSTM | 60.7 (98.2%) | 74.7 (93.3%) | 106.6 (64.8%) |
| GRU | 60.4 (98.2%) | 73.8 (93.2%) | 108.9 (61.7%) |
| TCN | 60.5 (98.3%) | 75.1 (92.5%) | 104.9 (66.5%) |

The four networks produce close task results. At d=12, TCN has the lowest mean completion time, 104.9 steps, and the highest success rate, 66.5%. Across this experiment, the effect of changing the network is smaller than the target-selection gains in B. [Configuration and paired results](results/group_a/REPORT.md).

### B — Coordinate prediction, direction probabilities, and disk selection

| Method | d=6 | d=8 | d=12 |
|---|---:|---:|---:|
| Linear | 81.4 (86.0%) | 106.9 (62.5%) | 132.9 (29.5%) |
| Coordinate LSTM | 102.6 (62.8%) | 118.7 (43.3%) | 137.2 (18.5%) |
| Direction LSTM + mode | 69.7 (93.2%) | 89.1 (81.3%) | 117.0 (49.7%) |
| Direction LSTM + disk | 60.7 (98.2%) | 74.7 (93.3%) | 106.6 (64.8%) |

Direction-probability prediction improves task performance over coordinate LSTM in this setting. Switching from mode to disk on **the same prediction samples** reduces mean completion time by **8.95, 14.48, and 10.39 steps**, and raises success by **5.00, 12.00, and 15.17 percentage points**. Selecting the area the sensor can cover makes the probability forecast more useful for collection. [Full comparison](results/group_b/REPORT.md).

### C — Vehicle predictors under the same step controller

| Method | d=6 | d=8 | d=12 |
|---|---:|---:|---:|
| Latest report | 141.4 (13.5%) | 143.0 (10.5%) | 149.2 (1.5%) |
| Linear | 81.4 (86.0%) | 106.9 (62.5%) | 132.9 (29.5%) |
| VAR | 114.2 (47.5%) | 130.6 (28.5%) | 145.0 (8.5%) |
| Coordinate RNN | 106.4 (57.2%) | 125.1 (32.7%) | 140.8 (13.8%) |
| Coordinate LSTM | 102.6 (62.8%) | 118.7 (43.3%) | 137.2 (18.5%) |
| Coordinate GRU | 101.5 (68.5%) | 116.0 (48.3%) | 136.3 (20.5%) |
| Coordinate TCN | 93.5 (73.5%) | 113.1 (50.7%) | 134.1 (23.8%) |
| Direction LSTM + disk | 60.7 (98.2%) | 74.7 (93.3%) | 106.6 (64.8%) |
| Goal filter + disk | 60.3 (97.5%) | 73.2 (94.0%) | 103.5 (70.5%) |

Direction LSTM + disk and goal filtering achieve the strongest results in this pure-rule comparison. Coordinate TCN leads the coordinate networks; linear prediction is also an effective baseline. Prediction quality is measured both by position error and by sensing-radius hit rate: at d=12, coordinate GRU has a 6.24-cell mean error and 7.13% radius-hit rate, while direction LSTM + disk has 6.73 cells and 24.54%, respectively. The radius metric helps explain their task success rates of 20.5% and 64.8%.

**Oracle diagnostic:** using the true next position with the same step controller gives 100% task success and mean completion times of 37.6 / 40.0 / 45.0 steps. [Predictor results and metrics](results/group_c/REPORT.md).

### D — Step tracking versus early rendezvous

Both controllers receive the same forecast covering the current time through 34 future steps. Step tracking uses t+1; the original rendezvous planner uses the forecast sequence to select and wait at a meeting point.

| Method | d=6 | d=8 | d=12 |
|---|---:|---:|---:|
| Linear / step tracking | 81.4 (86.0%) | 106.9 (62.5%) | 132.9 (29.5%) |
| Linear / rendezvous | 76.8 (91.0%) | 98.4 (72.0%) | 130.4 (34.5%) |
| Coordinate LSTM / step tracking | 102.6 (62.8%) | 118.7 (43.3%) | 137.2 (18.5%) |
| Coordinate LSTM / rendezvous | 126.4 (35.8%) | 134.0 (24.8%) | 140.3 (15.8%) |
| Direction LSTM + disk / step tracking | 60.7 (98.2%) | 74.7 (93.3%) | 106.6 (64.8%) |
| Direction LSTM + disk / rendezvous | 102.4 (70.3%) | 112.1 (58.3%) | 124.8 (41.5%) |

With linear prediction, rendezvous reduces average completion time by **4.63 / 8.55 / 2.49 steps**, with success gains of **5.0 / 9.5 / 5.0 percentage points**. For both LSTM pipelines, step tracking achieves faster completion and higher success. The results give a practical controller pairing: linear works well with the original rendezvous planner, while the tested LSTM forecasts work better with next-step tracking. [Paired results and replays](results/group_d/REPORT.md).

### E — Double DQN forecast inputs and rule priors

All conditions use linear prediction, the same step rule, three 128-unit LeakyReLU hidden layers, and 600,000 environment steps per seed. Validation runs every 10,000 steps on 50 routes and selects the checkpoint for independent testing.

| Condition | Forecast horizons | Rule action as input | Rule prior | Input dimensions |
|---|---|---|---:|---:|
| E1 | None | No | 0 | 18 |
| E2 | (1,) | No | 0 | 20 |
| E3 | (1,) | Yes | 0 | 37 |
| E4 | (1,) | Yes | 0.1 | 37 |
| E5 | (1,) | No | 0.1 | 20 |
| E3_h3 | (4,8,12) | Yes | 0 | 41 |

| Method | d=6 | d=8 | d=12 |
|---|---:|---:|---:|
| E1 base inputs | 60.2 (87.2%) | 87.8 (58.8%) | 115.2 (37.0%) |
| E2 + forecast | 46.7 (96.8%) | 51.0 (94.8%) | 81.7 (72.3%) |
| E3 + rule action | 43.6 (99.0%) | 51.6 (95.5%) | 74.9 (82.0%) |
| E4 E3 + prior 0.1 | 44.0 (99.5%) | 51.7 (96.5%) | 71.4 (86.3%) |
| E5 E2 + prior 0.1 | 43.0 (98.2%) | 52.5 (96.3%) | 74.2 (81.0%) |
| E3_h3 E3 with horizons (4,8,12) | 44.0 (98.3%) | 52.9 (96.3%) | 72.2 (83.3%) |

Adding forecast positions (E2 versus E1) reduces mean completion time by **13.53 / 36.78 / 33.49 steps**. Rule-action inputs provide further gains at d=6 and d=12. With identical inputs, E4 versus E3 shows the clearest rule-prior benefit in **early learning**: mean validation success over the first 100,000 steps rises by **16.20 / 20.87 / 13.53 percentage points**. The final d=12 test success is 86.3% for E4 and 82.0% for E3; their average task times are 71.4 and 74.9 steps.

At d=12, E4 completes collection in 87.8% of episodes, with a mean collection time of 43.1 steps among episodes that collect successfully. The pure-rule linear baseline completes the full task in 29.5% of episodes with a 132.9-step mean. These are whole-policy comparisons: the rule waits for the first report, while DQN can act using learned route patterns before it arrives.

![Double DQN validation learning curves](results/group_e/validation_curves.png)

Curves show the three-seed mean; shading spans the minimum and maximum seed values. [E report](results/group_e/REPORT.md) · [Learning summary](results/group_e/learning_summary.csv) · [Training records](results/group_e/training_summary.csv).

### Result files and evaluation metrics

Each group publishes `summary.csv`, `paired_summary.csv`, `paired_routes.csv`, and its experiment report under `results/group_a` through `results/group_e`. They record task success, collection success, collection completion time, total task steps, and paired route differences. Collection time averages episodes with successful collection; total task steps include all episodes. Paired 95% intervals use 10,000 route-bootstrap samples after averaging model-seed differences within each route.

## Observation and checkpoint interfaces

`ObservationAgent` encodes the shared base features in this order:

```text
uav_pos, uav_speed, uav_goal, car_pos, time, sensing_progress,
sensing_complete, sensing_failed, relative_car, relative_uav_goal,
car_move_phase, observation_age, has_observation
```

The grid observation has 18 dimensions. Continuous mode appends the two components of `uav_velocity` by default, giving 20 dimensions. Optional `rule_action` adds 17 dimensions and each forecast horizon adds two relative-position features. In A–E the greedy rule targets t+1. E5 stores the rule action separately in replay.

Forecasts are aligned with report timestamps: at current step 20, a last report from step 12 requires a nine-step prediction to target step 21. Run metadata records feature order, dimensions, horizons, rule source/prior, hidden widths, activation, training steps, and true-future-information usage.

Grid checkpoints use DQN v9 or PPO v2. Continuous checkpoints use DQN v10 or PPO v3. Evaluation restores the saved motion model and parameters. Train new weights when switching motion models. [Legacy compatibility records](results/group_e/compatibility.json)

## Reproduce the experiments

Install a PyTorch build suited to your machine, then run from the repository root. B supplies shared predictor weights; C supplies the reference route results used by D and E. The recorded neural-predictor runs use CUDA on an RTX 5090 D; DQN runs on CPU.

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


Groups A, C, D, and E also accept `--smoke` for small runs. Models and training logs are written to `outputs/`; published result tables and replays live in `results/`. To evaluate and replay one E4 checkpoint after training:

```powershell
python evaluate.py --policy dqn --checkpoint outputs/group_e/E4_d12_s0/best_model.pt --episodes 200 --output-dir outputs/e4_eval
python demo.py --policy dqn --checkpoint outputs/group_e/E4_d12_s0/best_model.pt --seed 3000000 --no-gif --output-dir outputs/e4_replay
python -m unittest discover -s tests -q
```


## Code map and completed validation

| Entry | Role |
|---|---|
| `uav_demo/environment.py`, `observation.py` | Environment, delayed reports, shared features |
| `uav_demo/roads.py`, `car_dynamics.py`, `dynamics.py` | Road routing, steering, UAV velocity and braking |
| `uav_demo/prediction.py`, `sequence_prediction.py` | Forecast adapter and coordinate sequence models |
| `uav_demo/predictive_planner.py` | Multi-step rendezvous planning |
| `uav_demo/agent.py`, `ppo.py` | Double DQN and PPO |
| `train.py`, `evaluate.py`, `demo.py` | Training, independent evaluation, replay |
| `experiments/group_a.py` … `group_e.py` | Paired experiment protocols |
| `deploy/policy.py` | Deployment loading and policy inference |

The completed E validation contains **153 passing tests**, six legacy compatibility checks, and deployment/evaluation action and legal-mask agreement for the first test route of all 54 trained models. Training, validation selection, evaluation, replay, and deployment loading have been exercised for DQN and PPO; A–E focuses on predictors, rules, and DQN. [Test log](results/group_e/tests.log) · [Result verification](results/group_e/verification.json) · [Deployment guide](deploy/README.md).

Earlier experiments remain available as separate references: [32-route integration runs](results/integration/REPORT.md), [historical local experiments](README_LOCAL.md), and [original project plan](PROJECT_PLAN.md).

Run `python -m unittest discover -s tests -q` to check the current suite. All **190 tests** passed on December 13, 2026, including road routing, continuous sensing, suggested actions and deployment checks.

## Collaboration records and job queues

The remote version's `--no-rule-action-input` option is supported: rule-action columns remain in replay features for the prior and are removed before the network forward pass. This coexists with E5's separate replay field. The prior subtracts `rule_prior` from actions that differ from the rule, while the raw network learns residual Q-values.

The [CPU jobs](experiments/jobs_table3_4k_cpu.txt) and [GPU jobs](experiments/jobs_table3_4k_gpu.txt) retain the table 3 configuration of 4,000 episodes and three 128-unit layers, run by the [queue script](experiments/run_queue.sh). Evaluation defaults to 200 test routes; predictor loading retains its saved device setting, with fallback when CUDA is unavailable.

The following records retain both contributors' earlier settings and results; A–E uses the shared protocol above.

| Date | By | Setting | Recorded result |
|---|---|---|---|
| 10-22 | lhy | 50×50, car starts from a fixed corner, no delay, 1 training seed | 100 test routes: DQN and greedy pursuit both 100% success, 43.8 / 43.6 steps |
| 11-04 | lhy | 15×15, fixed route, delay 3 | 100 test routes: DQN 95% success, predictive planner 59% |
| 11-09 to 11-11 | lhy | RNN / LSTM / GRU, TCN and VAR predictors trained with MSE | Later compared on random routes: all worse than linear prediction; the direction LSTM was adapted from their LSTM and MLP direction classifier |
| 11-05 to 11-24 | karnes | Random routes, delay 8 / 12, 10 seeds each, failure counted as 150 steps | Pure DQN 100.8 / 122.4 steps; rule + prior: linear 56.8 / 80.9, direction LSTM 53.7 / 72.0, goal filter 53.8 / 69.1 |
| 11-25 | karnes | Rule action only in the prior, not in the network input; delay 6 / 8 / 12, 3 seeds | 1500 episodes (`jobs_table3_4k_*.txt` without `--episodes 4000`): direction LSTM 15.4 / 9.0 / 2.7 steps worse than with the rule action as input. 4000 episodes: linear within 4 steps at all delays; direction LSTM d=6 seed 0 equal (43.9). The recorded table 3 rerun configuration uses 4000 episodes (`jobs_table3_4k_*.txt`) |
