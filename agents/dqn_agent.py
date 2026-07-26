"""
dqn_agent.py
============
标准 DQN 智能体（Deep Q-Network）

DQN 由 DeepMind 于 2015 年发表在 Nature 上，是将深度神经网络与强化学习结合的里程碑工作。
核心思想：用深度神经网络近似 Q 函数，Q(s, a) 表示在状态 s 下采取动作 a 的期望累积回报。

两大关键技术：
    1. 经验回放（Experience Replay）：
       将历史经验 (s, a, r, s', done) 存入回放缓冲区，
       训练时随机采样打破时序相关性，提高样本利用率。

    2. 目标网络（Target Network）：
       使用独立的目标网络计算 TD 目标值，每隔 C 步同步一次参数，
       避免训练目标快速变化导致不稳定。

Q 值更新（Bellman 方程）：
    TD 目标：y = r + γ * max_a' Q_target(s', a')  （若 done 则 y = r）
    损失函数：L = E[(Q_online(s, a) - y)²]

网络结构（全连接网络）：
    输入层：4 个神经元（对应 4 个状态变量）
    隐藏层：两层，每层 128 个神经元，ReLU 激活
    输出层：2 个神经元（对应 2 个动作的 Q 值）

ε-greedy 探索策略：
    以 ε 概率随机探索，以 (1-ε) 概率贪心选最优动作。
    ε 随训练进度从 eps_start 线性/指数衰减到 eps_end。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys

# 将项目根目录加入路径（使得跨目录导入正常工作）
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.replay_buffer import ReplayBuffer


# ============================================================
# Q 网络定义
# ============================================================

class QNetwork(nn.Module):
    """
    Q 值函数近似网络（全连接神经网络）。

    输入：状态向量 s，shape=(batch_size, 4)
    输出：每个动作的 Q 值，shape=(batch_size, 2)
    """

    def __init__(self, state_dim: int = 4, action_dim: int = 2, hidden_dim: int = 128):
        """
        参数：
            state_dim  : 状态空间维度（CartPole 为 4）
            action_dim : 动作空间维度（CartPole 为 2）
            hidden_dim : 隐藏层神经元数量（默认 128）
        """
        super(QNetwork, self).__init__()

        # 三层全连接网络
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),   # 输入层 → 隐藏层1
            nn.ReLU(),                           # 激活函数
            nn.Linear(hidden_dim, hidden_dim),  # 隐藏层1 → 隐藏层2
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),  # 隐藏层2 → 输出层
        )

        # 网络权重初始化（He 初始化适合 ReLU 激活）
        self._init_weights()

    def _init_weights(self):
        """使用 He 初始化（kaiming_uniform）初始化线性层权重。"""
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，计算每个动作的 Q 值。"""
        return self.net(x)


# ============================================================
# DQN 智能体
# ============================================================

class DQNAgent:
    """
    标准 DQN 智能体。

    训练流程（每步）：
        1. 用 ε-greedy 策略选择动作
        2. 执行动作，获得 (s, a, r, s', done)
        3. 将经验存入回放缓冲区
        4. 从缓冲区随机采样 batch
        5. 计算 TD 目标 y = r + γ * max Q_target(s')
        6. 计算损失 L = MSE(Q_online(s,a), y)
        7. 反向传播更新 Q_online 参数
        8. 每 target_update_freq 步同步 Q_target = Q_online
        9. 衰减 ε
    """

    def __init__(
        self,
        state_dim:          int   = 4,
        action_dim:         int   = 2,
        hidden_dim:         int   = 128,
        lr:                 float = 5e-4,
        gamma:              float = 0.99,
        eps_start:          float = 1.0,
        eps_end:            float = 0.01,
        eps_decay:          int   = 500,
        batch_size:         int   = 64,
        buffer_capacity:    int   = 10000,
        target_update_freq: int   = 100,
        device:             str   = None
    ):
        """
        参数：
            state_dim          : 状态维度
            action_dim         : 动作维度
            hidden_dim         : 隐藏层大小
            lr                 : 学习率
            gamma              : 折扣因子（对未来奖励的重视程度，接近1更重视长远）
            eps_start          : 初始探索率（1.0 = 完全随机探索）
            eps_end            : 最终探索率（0.01 = 99% 贪心）
            eps_decay          : ε 衰减周期（episode 数）
            batch_size         : 每次训练的样本数
            buffer_capacity    : 经验回放池容量
            target_update_freq : 目标网络更新频率（步数）
            device             : 计算设备（自动检测 cuda/mps/cpu）
        """
        self.state_dim          = state_dim
        self.action_dim         = action_dim
        self.gamma              = gamma
        self.eps_start          = eps_start
        self.eps_end            = eps_end
        self.eps_decay          = eps_decay
        self.batch_size         = batch_size
        self.target_update_freq = target_update_freq
        self.name               = "DQN"

        # 自动选择计算设备
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)

        # 在线网络（被训练）和目标网络（提供稳定的 TD 目标）
        self.q_online = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.q_target = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        # 初始时目标网络 = 在线网络
        self.q_target.load_state_dict(self.q_online.state_dict())
        self.q_target.eval()  # 目标网络不需要梯度

        # 优化器
        self.optimizer = optim.Adam(self.q_online.parameters(), lr=lr)
        # 损失函数（Smooth L1 Loss 比 MSE 对离群点更鲁棒）
        self.loss_fn = nn.SmoothL1Loss()

        # 经验回放缓冲区（均匀采样）
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        # 训练步数计数器（用于目标网络更新和 ε 衰减）
        self.total_steps    = 0
        self.episode_count  = 0

        # 记录最近一次的训练损失和 Q 值（供日志使用）
        self.last_loss   = 0.0
        self.last_avg_q  = 0.0

    @property
    def epsilon(self) -> float:
        """
        当前探索率 ε（指数衰减）。
        episode_count 增加时 ε 从 eps_start 指数衰减到 eps_end。
        """
        # 指数衰减公式：ε = eps_end + (eps_start - eps_end) * exp(-episode / eps_decay)
        import math
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(
            -self.episode_count / self.eps_decay
        )

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        使用 ε-greedy 策略选择动作。

        参数：
            state    : 当前状态，shape=(4,)
            training : 是否在训练阶段（测试时 training=False 关闭随机探索）

        返回：
            action : 0 或 1
        """
        # 训练阶段：以 ε 概率随机探索
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)

        # 贪心选择：选 Q 值最大的动作
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_online(state_tensor)
        return int(q_values.argmax().item())

    def store_experience(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """将一条经验存入回放缓冲区。"""
        self.replay_buffer.push(state, action, reward, next_state, done)
        self.total_steps += 1

    def train_step(self) -> float:
        """
        执行一步训练（从缓冲区采样 → 计算损失 → 反向传播）。

        返回：
            loss : 本步的训练损失（若缓冲区不够则返回 0.0）
        """
        # 缓冲区未满时不训练
        if not self.replay_buffer.is_ready(self.batch_size):
            return 0.0

        # 从缓冲区均匀采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        # 转换为 PyTorch 张量
        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)

        # ---- 计算 TD 目标 ----
        with torch.no_grad():
            # 用目标网络计算下一状态的最大 Q 值
            next_q = self.q_target(next_states_t).max(dim=1)[0]
            # TD 目标：y = r + γ * max Q(s') * (1 - done)
            # done=1 时 (1-done)=0，终止状态没有未来奖励
            target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        # ---- 计算当前 Q 值 ----
        # q_online(s) 输出所有动作的 Q 值，用 gather 取出实际执行的动作的 Q 值
        current_q = self.q_online(states_t).gather(
            dim=1, index=actions_t.unsqueeze(1)
        ).squeeze(1)

        # ---- 计算损失并反向传播 ----
        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪：防止梯度爆炸（限制梯度范数不超过 10）
        torch.nn.utils.clip_grad_norm_(self.q_online.parameters(), max_norm=10.0)
        self.optimizer.step()

        # ---- 定期同步目标网络 ----
        if self.total_steps % self.target_update_freq == 0:
            self.q_target.load_state_dict(self.q_online.state_dict())

        # 记录统计数据
        self.last_loss = float(loss.item())
        self.last_avg_q = float(current_q.mean().item())

        return self.last_loss

    def end_episode(self):
        """每个 episode 结束后调用，更新 episode 计数器（用于 ε 衰减）。"""
        self.episode_count += 1

    def save_model(self, path: str):
        """保存模型权重到文件。"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "q_online":      self.q_online.state_dict(),
            "q_target":      self.q_target.state_dict(),
            "optimizer":     self.optimizer.state_dict(),
            "total_steps":   self.total_steps,
            "episode_count": self.episode_count,
        }, path)

    def load_model(self, path: str):
        """从文件加载模型权重。"""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_online.load_state_dict(checkpoint["q_online"])
        self.q_target.load_state_dict(checkpoint["q_target"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.total_steps   = checkpoint.get("total_steps", 0)
        self.episode_count = checkpoint.get("episode_count", 0)
        print(f"  模型已从 {path} 加载（第 {self.episode_count} 轮）")

    def reset(self):
        """重置智能体（测试时调用，清除探索状态）。"""
        pass
