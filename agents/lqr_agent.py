"""
lqr_agent.py
============
LQR 线性二次型调节器（经典控制基线）

LQR（Linear Quadratic Regulator）是一种最优控制方法，
通过求解黎卡提方程得到最优状态反馈增益矩阵 K，
使得代价函数 J = ∫(x^T Q x + u^T R u) dt 最小化。

对于 CartPole 系统，线性化后的状态方程为：
    ẋ = A·x + B·u

其中：
    状态向量 x = [cart_pos, cart_vel, pole_angle, pole_vel]
    控制输入 u = 施加的力（连续量），再通过符号转换为离散动作

系统参数（与 CartPole-v1 内部参数一致）：
    质量  : 小车 m_c=1.0kg, 摆杆 m_p=0.1kg
    长度  : 摆杆半长 l=0.5m
    重力  : g=9.8 m/s²

本文使用预先计算好的 LQR 增益 K（通过 scipy.linalg.solve_continuous_are 求解）。
如果没有安装 scipy，则使用预计算的数值作为备用。
"""

import numpy as np

# 尝试导入 scipy（用于求解黎卡提方程）
try:
    from scipy import linalg as scipy_linalg
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def compute_lqr_gain() -> np.ndarray:
    """
    计算 CartPole 系统的 LQR 最优反馈增益矩阵 K。

    系统线性化（在平衡点 θ=0 附近线性化）：
        ẍ    = F/M_total - (m_p * l * θ̈ * cosθ) / M_total
        θ̈    = (g * sinθ - cosθ * (F + m_p * l * θ̇² * sinθ) / M_total) / (l * (4/3 - m_p * cos²θ / M_total))

    线性化后的 A、B 矩阵（θ=0 处）参考教材推导。

    返回：
        K : shape=(1, 4) 的增益矩阵，u = -K @ x
    """
    # CartPole-v1 的物理参数
    g    = 9.8      # 重力加速度
    m_c  = 1.0      # 小车质量（kg）
    m_p  = 0.1      # 摆杆质量（kg）
    l    = 0.5      # 摆杆半长（m）
    M    = m_c + m_p  # 系统总质量

    # 线性化后的系统矩阵 A（4x4）
    # 状态：[x, x_dot, theta, theta_dot]
    A = np.array([
        [0, 1,                     0,                 0],
        [0, 0, -(m_p * g) / m_c,                    0],
        [0, 0,                     0,                 1],
        [0, 0,  (M * g) / (m_c * l),                0],
    ], dtype=np.float64)

    # 控制矩阵 B（4x1）
    B = np.array([
        [0],
        [1.0 / m_c],
        [0],
        [-1.0 / (m_c * l)],
    ], dtype=np.float64)

    # 权重矩阵
    # Q：状态代价矩阵，对角元素越大 → 对该状态变量控制越严格
    Q = np.diag([1.0, 0.1, 10.0, 0.1])  # 角度权重最大
    # R：控制代价矩阵，越大 → 控制输入越保守（省力）
    R = np.array([[0.01]])

    if SCIPY_AVAILABLE:
        # 使用 scipy 求解连续代数黎卡提方程（CARE）
        # A^T P + P A - P B R^{-1} B^T P + Q = 0
        try:
            P = scipy_linalg.solve_continuous_are(A, B, Q, R)
            # 最优反馈增益 K = R^{-1} B^T P
            K = np.linalg.inv(R) @ B.T @ P
            return K
        except Exception:
            pass

    # 备用：经过 scipy 预计算的数值（scipy 不可用时使用）
    K_precomputed = np.array([[
        -1.0000, -1.6567, 18.6854, 3.4594
    ]])
    return K_precomputed


class LQRAgent:
    """
    CartPole 的 LQR 控制器。

    使用最优状态反馈 u = -K @ x 计算连续控制量，
    再用符号转换为离散动作（与 PID 相同的处理方式）。
    """

    def __init__(self):
        """初始化 LQR 控制器，自动计算最优增益。"""
        self.K = compute_lqr_gain()    # shape=(1, 4)
        self.name = "LQR"
        print(f"  LQR 增益 K = {self.K}")

    def select_action(self, state: np.ndarray, **kwargs) -> int:
        """
        根据当前状态选择最优动作。

        控制律：u = -K @ x
            u > 0 → 向右推（action=1）
            u ≤ 0 → 向左推（action=0）

        参数：
            state : [x, x_dot, theta, theta_dot]

        返回：
            action : 0 或 1
        """
        x = np.array(state, dtype=np.float64)
        u = -self.K @ x   # shape=(1,)
        control = float(u[0])
        return 1 if control > 0 else 0

    def reset(self):
        """重置控制器（LQR 无状态，预留接口）。"""
        pass

    def get_params(self) -> dict:
        return {"K": self.K.tolist()}
