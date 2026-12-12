"""线性预测器：沿最近一次观测到的位移方向匀速外推。

作为与 LSTM 等同接口的预测器，供规则（rule_source=predictor）和 DQN 预测特征共用同一个估计。
格点模式按移动时钟取整，连续模式保留浮点位置。
"""

import numpy as np

from .prediction import observed_motion


def continuous_linear_forecast(history, grid_size, steps):
    """用报告时间差求格/决策步，按相对最后报告的步数外推。"""
    velocity = observed_motion(history, move_every=None)
    positions = np.asarray(history[-1][1]) + np.asarray(steps)[:, None] * velocity
    return np.clip(positions, 0, grid_size - 1)


class LinearPredictor:
    model_type = "linear"

    def predict_positions(self, history, grid_size: int, steps, move_every: int | None = 1) -> np.ndarray:
        """steps 相对最后报告时刻；每步按车辆移动时钟计入可移动次数。"""
        if move_every is None:
            return continuous_linear_forecast(history, grid_size, steps)
        report_time, position = history[-1]
        velocity = observed_motion(history, move_every)
        last = grid_size - 1
        forecasts = []
        for step in steps:
            moves = sum((report_time + k) % move_every == 0 for k in range(1, step + 1))
            point = np.clip(np.asarray(position, dtype=np.float64) + moves * velocity, 0, last)
            forecasts.append(np.trunc(point))
        return np.asarray(forecasts, dtype=np.float32)

    def export_state(self) -> dict:
        return {"model_type": self.model_type}
