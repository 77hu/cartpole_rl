"""
cartpole_constrained.py
=======================
带机械约束的扩展 CartPole 仿真环境（创新点之一）

在 OpenAI Gym 原版 CartPole-v1 的基础上，增加了三种真实机械系统中常见的非线性约束：
  1. 执行器一阶延迟（Actuator Delay）：模拟电机响应迟滞
  2. 输出力饱和约束（Force Saturation）：模拟电机最大输出限制
  3. 可选传感器高斯噪声（Sensor Noise）：模拟陀螺仪/编码器测量误差

这使得仿真环境更接近真实工程系统，同时也让强化学习算法面临更大挑战。

环境参数说明：
  - tau_delay   : 执行器延迟时间（秒），默认 0.0（无延迟）
  - force_max   : 最大输出力（牛顿），默认 10.0（原版也是10N）
  - obs_noise_std: 观测噪声标准差，默认 0.0（无噪声）

坐标系与状态变量（与原版 CartPole 一致）：
  state[0] = x          小车位置（米）
  state[1] = x_dot      小车速度（米/秒）
  state[2] = theta      摆杆角度（弧度，0 为竖直向上）
  state[3] = theta_dot  摆杆角速度（弧度/秒）

终止条件（与原版一致）：
  - |x| > 2.4 米（小车出界）
  - |theta| > 12° ≈ 0.2095 弧度（摆杆倾倒）
  - episode 步数超过 500 步（视为成功）
"""

import gymnasium as gym
import numpy as np
from collections import deque


class CartPoleConstrainedEnv(gym.Wrapper):
    """
    CartPole 约束扩展环境。

    继承自 gym.Wrapper，在原版 CartPole-v1 的基础上包装一层约束逻辑。
    gym.Wrapper 的好处是可以直接复用原版的物理仿真代码，只需修改动作和观测。

    使用方式：
        env = CartPoleConstrainedEnv(tau_delay=0.1, force_max=8.0, obs_noise_std=0.01)
        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step(action)
    """

    def __init__(
        self,
        tau_delay: float = 0.0,
        force_max: float = 10.0,
        obs_noise_std: float = 0.0,
        render_mode: str = None
    ):
        """
        初始化约束环境。

        参数：
            tau_delay     : 执行器一阶延迟时间（秒）。
                            原版仿真步长 dt=0.02s，delay_steps = round(tau_delay / 0.02)。
                            delay_steps=0 即为无延迟（与原版相同）。
            force_max     : 最大输出力（牛顿）。
                            原版固定为 ±10N（push_left=-10, push_right=+10）。
                            设置更小的值会使控制更困难。
            obs_noise_std : 观测噪声标准差（同时作用于4个状态变量）。
                            建议取值范围 0.0 ~ 0.05。
            render_mode   : 渲染模式，'human' 表示打开窗口可视化，None 表示不渲染。
        """
        # 创建底层原版 CartPole 环境
        base_env = gym.make("CartPole-v1", render_mode=render_mode)
        super().__init__(base_env)

        # 保存约束参数
        self.tau_delay = tau_delay
        self.force_max = force_max
        self.obs_noise_std = obs_noise_std

        # ----- 延迟相关 -----
        # 仿真步长（CartPole-v1 内部固定为 0.02s）
        self.dt = 0.02
        # 将延迟时间换算为整数步数（四舍五入）
        # 例如 tau_delay=0.1s，dt=0.02s → delay_steps=5
        self.delay_steps = max(0, round(tau_delay / self.dt))
        # 用双端队列作为动作缓冲区，maxlen 即为延迟步数+1
        # deque 满了之后插入新元素会自动弹出最旧的元素
        # 初始填充 0（无动作）
        if self.delay_steps > 0:
            self.action_buffer = deque(
                [0] * self.delay_steps,
                maxlen=self.delay_steps
            )
        else:
            self.action_buffer = None

        # ----- 力饱和相关 -----
        # 原版 CartPole 的力大小固定为 10N
        # 这里用 force_max 对施加的力做截断
        # 注意：CartPole 的动作是离散的（0 或 1），代表施力方向
        # 我们在底层仿真之前把原版的 force（10N）替换为 force_max
        # 通过直接修改底层环境的 force_mag 属性实现
        self.env.unwrapped.force_mag = force_max

        # 记录约束参数供外部查询
        self.constraint_info = {
            "tau_delay": tau_delay,
            "delay_steps": self.delay_steps,
            "force_max": force_max,
            "obs_noise_std": obs_noise_std,
        }

    def reset(self, seed=None, options=None):
        """
        重置环境到初始状态。
        同时清空延迟缓冲区，避免上一轮的动作影响本轮。
        """
        obs, info = self.env.reset(seed=seed, options=options)

        # 清空并重新初始化延迟缓冲区
        if self.delay_steps > 0:
            self.action_buffer = deque(
                [0] * self.delay_steps,
                maxlen=self.delay_steps
            )

        # 对初始观测加噪声
        obs = self._add_noise(obs)
        info.update(self.constraint_info)
        return obs, info

    def step(self, action: int):
        """
        执行一步仿真。

        延迟逻辑说明：
            t=0  时刻：agent 发出动作 a0，缓冲区存入 a0，实际执行 a_delayed（初始为0）
            t=1  时刻：agent 发出动作 a1，缓冲区存入 a1，实际执行 a0
            t=5  时刻：agent 发出动作 a5，缓冲区存入 a5，实际执行 a0（delay=5步）
        即：当前时刻 agent 发出的动作，要等 delay_steps 步后才真正作用于系统。

        参数：
            action : 智能体选择的动作（0=向左推, 1=向右推）

        返回：
            obs         : 带噪声的新状态观测
            reward      : 奖励（本环境保持原版设计：每步存活 +1）
            terminated  : 是否因物理失败而终止（摆倒或出界）
            truncated   : 是否因达到最大步数而截断
            info        : 额外信息字典
        """
        if self.delay_steps > 0:
            # 取出延迟后要执行的动作（缓冲区最左边 = 最旧的动作）
            delayed_action = self.action_buffer[0]
            # 将当前动作放入缓冲区右端（最旧的自动从左端弹出）
            self.action_buffer.append(action)
            # 底层仿真使用的是延迟后的动作
            actual_action = delayed_action
        else:
            actual_action = action

        # 调用底层原版 CartPole 执行一步
        obs, reward, terminated, truncated, info = self.env.step(actual_action)

        # 对观测加噪声
        obs = self._add_noise(obs)

        info.update(self.constraint_info)
        info["actual_action"] = actual_action  # 记录实际执行的动作
        return obs, reward, terminated, truncated, info

    def _add_noise(self, obs: np.ndarray) -> np.ndarray:
        """
        向观测添加零均值高斯噪声。

        参数：
            obs : 原始观测数组，shape=(4,)
        返回：
            加噪后的观测数组
        """
        if self.obs_noise_std > 0.0:
            noise = np.random.normal(0.0, self.obs_noise_std, size=obs.shape)
            obs = obs + noise
        return obs.astype(np.float32)

    def get_constraint_info(self) -> dict:
        """返回当前环境的约束参数字典，方便记录实验配置。"""
        return self.constraint_info.copy()


# ============================================================
# 便捷工厂函数：快速创建不同约束程度的环境
# ============================================================

def make_ideal_env(render_mode=None) -> CartPoleConstrainedEnv:
    """
    创建理想环境（无任何约束）。
    等价于原版 CartPole-v1，用作基线对照。
    """
    return CartPoleConstrainedEnv(
        tau_delay=0.0,
        force_max=10.0,
        obs_noise_std=0.0,
        render_mode=render_mode
    )


def make_delayed_env(tau_delay: float = 0.1, render_mode=None) -> CartPoleConstrainedEnv:
    """
    创建带执行器延迟的环境。

    参数：
        tau_delay : 延迟时间（秒），建议范围 0.05 ~ 0.20
    """
    return CartPoleConstrainedEnv(
        tau_delay=tau_delay,
        force_max=10.0,
        obs_noise_std=0.0,
        render_mode=render_mode
    )


def make_saturated_env(force_max: float = 6.0, render_mode=None) -> CartPoleConstrainedEnv:
    """
    创建带力饱和约束的环境。

    参数：
        force_max : 最大输出力（牛顿），建议范围 4 ~ 10
    """
    return CartPoleConstrainedEnv(
        tau_delay=0.0,
        force_max=force_max,
        obs_noise_std=0.0,
        render_mode=render_mode
    )


def make_full_constrained_env(render_mode=None) -> CartPoleConstrainedEnv:
    """
    创建同时具有延迟+饱和+噪声的完全约束环境。
    用于测试算法在最恶劣条件下的鲁棒性。
    """
    return CartPoleConstrainedEnv(
        tau_delay=0.1,
        force_max=8.0,
        obs_noise_std=0.01,
        render_mode=render_mode
    )


# ============================================================
# 快速测试：运行此文件可验证环境是否正常工作
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("测试约束环境是否正常工作...")
    print("=" * 50)

    # 测试各种环境
    envs_to_test = {
        "理想环境":     make_ideal_env(),
        "延迟环境":     make_delayed_env(tau_delay=0.1),
        "饱和环境":     make_saturated_env(force_max=6.0),
        "完全约束环境": make_full_constrained_env(),
    }

    for name, env in envs_to_test.items():
        obs, info = env.reset(seed=42)
        print(f"\n[{name}]")
        print(f"  约束参数: {env.get_constraint_info()}")
        print(f"  初始观测: {obs}")

        total_reward = 0
        for step in range(200):
            action = env.action_space.sample()  # 随机动作
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break

        print(f"  随机策略存活步数: {step + 1}，总奖励: {total_reward}")
        env.close()

    print("\n所有环境测试通过！")
