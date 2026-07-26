"""
pid_agent.py
============
PID 控制器（经典控制基线）

PID（比例-积分-微分）控制器是最广泛应用的工程控制算法。
对于 CartPole 这类欠驱动系统，通常使用"串级 PID"或"状态反馈 PID"，
即同时对摆杆角度和小车位置进行控制。

本实现采用线性组合方式：
    control = Kp_theta * theta + Kd_theta * theta_dot
            + Kp_x     * x     + Kd_x     * x_dot

由于 CartPole 的动作是离散的（左推/右推），用控制量的符号决定动作方向：
    control > 0 → 向右推（action=1）
    control ≤ 0 → 向左推（action=0）

参数整定方法：
    本实现使用经过调试的经验参数，可通过修改 Kp_theta 等参数进行调整。
    推荐使用齐格勒-尼科尔斯法或根轨迹法对 PID 参数进行系统整定。
"""

import numpy as np


class PIDAgent:
    """
    CartPole 的 PID 控制器。

    控制逻辑：
        摆杆角度误差 × Kp_theta + 角速度 × Kd_theta
        + 小车位置误差 × Kp_x   + 小车速度 × Kd_x
        → 正值向右，负值向左

    参数说明（通过多次仿真调试得到）：
        Kp_theta : 角度比例增益（最重要，直接影响平衡响应速度）
        Kd_theta : 角速度微分增益（抑制摆杆抖动）
        Kp_x     : 位置比例增益（防止小车偏移过远）
        Kd_x     : 速度微分增益（抑制小车漂移）
    """

    def __init__(
        self,
        Kp_theta: float = 25.0,
        Kd_theta: float = 5.0,
        Kp_x:     float = 1.0,
        Kd_x:     float = 2.0
    ):
        """
        初始化 PID 控制器。

        参数：
            Kp_theta : 摆杆角度比例增益，默认 25.0
            Kd_theta : 摆杆角速度微分增益，默认 5.0
            Kp_x     : 小车位置比例增益，默认 1.0
            Kd_x     : 小车速度微分增益，默认 2.0
        """
        self.Kp_theta = Kp_theta
        self.Kd_theta = Kd_theta
        self.Kp_x     = Kp_x
        self.Kd_x     = Kd_x

        # PID 控制器名称（用于日志和图表标签）
        self.name = "PID"

    def select_action(self, state: np.ndarray, **kwargs) -> int:
        """
        根据当前状态选择动作。

        参数：
            state : 当前状态数组 [x, x_dot, theta, theta_dot]

        返回：
            action : 0（向左）或 1（向右）
        """
        x, x_dot, theta, theta_dot = state

        # 计算控制量（线性状态反馈）
        # 摆杆倾向右（theta > 0）→ 需要向右推（正控制量）
        control = (
            self.Kp_theta * theta     # 角度误差项
            + self.Kd_theta * theta_dot  # 角速度阻尼项
            + self.Kp_x     * x      # 位置误差项
            + self.Kd_x     * x_dot  # 速度阻尼项
        )

        # 将连续控制量转换为离散动作
        return 1 if control > 0 else 0

    def reset(self):
        """重置控制器内部状态（PID 积分项）。本实现无积分项，预留接口。"""
        pass

    def get_params(self) -> dict:
        """返回控制器参数字典，用于记录实验配置。"""
        return {
            "Kp_theta": self.Kp_theta,
            "Kd_theta": self.Kd_theta,
            "Kp_x":     self.Kp_x,
            "Kd_x":     self.Kd_x,
        }
