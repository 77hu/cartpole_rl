"""
per_dqn_agent.py
================
PER-DQN 智能体（优先经验回放 DQN）【核心创新】

在标准 DQN 基础上，将均匀随机采样替换为优先经验回放（PER）。

创新动机：
    在带约束的非理想 CartPole 环境中（执行器延迟、力饱和），
    小车接近倾倒的"临界状态"经验数量少但信息量大（TD 误差大），
    均匀采样会让这些关键经验淹没在大量"已经学好的"平衡状态中。

    PER 通过给 TD 误差大的经验更高的采样概率，让智能体：
      1. 更高效地学习"难样本"（临界平衡状态）
      2. 在约束环境中比标准 DQN 收敛更快
      3. 最终控制性能更稳定

与标准 DQN 的区别（仅以下两处不同）：
    1. replay_buffer 替换为 PrioritizedReplayBuffer
    2. 采样时额外返回 IS 权重，损失函数用权重加权（修正采样偏差）
    3. 每次训练后更新被采样经验的优先级

参考文献：
    Schaul et al., "Prioritized Experience Replay", ICLR 2016.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.replay_buffer import PrioritizedReplayBuffer
from agents.dqn_agent import QNetwork   # 复用相同的网络结构


class PERDQNAgent:
    """
    优先经验回放 DQN 智能体（PER-DQN）。

    与 DQNAgent 保持相同的外部接口（select_action, store_experience, train_step），
    方便在实验中直接替换。

    关键改动：
        train_step() 中使用 IS 权重对损失进行加权：
            L = Σ w_i * (Q(s_i, a_i) - y_i)²
        其中 w_i 是重要性采样权重，用于消除优先级采样引入的偏差。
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
        # PER 专属参数
        per_alpha:          float = 0.6,   # 优先级指数
        per_beta_start:     float = 0.4,   # IS 修正指数初始值
        per_beta_frames:    int   = 100000,  # β 退火步数
        device:             str   = None
    ):
        """
        参数（除 PER 专属参数外，其余与 DQNAgent 相同）：

            per_alpha      : 优先级指数 α
                             0 = 均匀采样（退化为标准 DQN）
                             1 = 完全按优先级
                             推荐值：0.6
            per_beta_start : IS 修正指数 β 的初始值（推荐 0.4）
            per_beta_frames: β 从初始值线性退火到 1.0 所需步数
        """
        self.state_dim          = state_dim
        self.action_dim         = action_dim
        self.gamma              = gamma
        self.eps_start          = eps_start
        self.eps_end            = eps_end
        self.eps_decay          = eps_decay
        self.batch_size         = batch_size
        self.target_update_freq = target_update_freq
        self.name               = "PER_DQN"

        # 自动选择计算设备
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)

        # Q 网络（与标准 DQN 完全相同的网络结构）
        self.q_online = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.q_target = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.q_target.load_state_dict(self.q_online.state_dict())
        self.q_target.eval()

        self.optimizer = optim.Adam(self.q_online.parameters(), lr=lr)

        # ===== 核心改动：使用优先经验回放缓冲区 =====
        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=buffer_capacity,
            alpha=per_alpha,
            beta_start=per_beta_start,
            beta_frames=per_beta_frames,
        )

        self.total_steps    = 0
        self.episode_count  = 0
        self.last_loss      = 0.0
        self.last_avg_q     = 0.0

    @property
    def epsilon(self) -> float:
        """当前探索率（与 DQNAgent 相同的指数衰减）。"""
        import math
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(
            -self.episode_count / self.eps_decay
        )

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        使用 ε-greedy 策略选择动作（与标准 DQN 相同）。
        PER 只改变训练时的采样方式，不改变动作选择方式。
        """
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)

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
        """将经验存入优先经验回放缓冲区（初始优先级为当前最大值）。"""
        self.replay_buffer.push(state, action, reward, next_state, done)
        self.total_steps += 1

    def train_step(self) -> float:
        """
        执行一步 PER-DQN 训练。

        与标准 DQN 的区别：
            1. 采样时获得 IS 权重 w_i 和叶子节点索引 tree_idxes
            2. 损失 = Σ w_i * Huber(Q - y) （加权损失）
            3. 用 TD 误差更新对应经验的优先级

        返回：
            loss : 加权损失值
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return 0.0

        # ===== 核心改动1：按优先级采样，获得 IS 权重 =====
        (states, actions, rewards, next_states, dones,
         is_weights, tree_idxes) = self.replay_buffer.sample(self.batch_size)

        # 转换为张量
        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)
        # IS 权重张量
        weights_t     = torch.FloatTensor(is_weights).to(self.device)

        # 计算 TD 目标（与标准 DQN 相同）
        with torch.no_grad():
            next_q  = self.q_target(next_states_t).max(dim=1)[0]
            target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        # 计算当前 Q 值
        current_q = self.q_online(states_t).gather(
            dim=1, index=actions_t.unsqueeze(1)
        ).squeeze(1)

        # ===== 核心改动2：用 IS 权重加权损失 =====
        # TD 误差（每条经验的单独误差，用于更新优先级）
        td_errors = (current_q - target_q).detach()

        # 逐元素 Huber 损失（未归约）
        elementwise_loss = nn.functional.smooth_l1_loss(
            current_q, target_q, reduction="none"
        )
        # 用 IS 权重加权，消除优先级采样偏差
        weighted_loss = (weights_t * elementwise_loss).mean()

        self.optimizer.zero_grad()
        weighted_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_online.parameters(), max_norm=10.0)
        self.optimizer.step()

        # ===== 核心改动3：用 TD 误差更新优先级 =====
        td_errors_np = td_errors.abs().cpu().numpy()
        self.replay_buffer.update_priorities(tree_idxes, td_errors_np)

        # 定期同步目标网络
        if self.total_steps % self.target_update_freq == 0:
            self.q_target.load_state_dict(self.q_online.state_dict())

        self.last_loss  = float(weighted_loss.item())
        self.last_avg_q = float(current_q.mean().item())

        return self.last_loss

    def end_episode(self):
        """episode 结束后调用，更新 ε 衰减计数器。"""
        self.episode_count += 1

    def save_model(self, path: str):
        """保存模型权重。"""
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
        print(f"  PER-DQN 模型已从 {path} 加载")

    def reset(self):
        """重置智能体（测试时调用）。"""
        pass
