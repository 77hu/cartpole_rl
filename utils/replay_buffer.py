"""
replay_buffer.py
================
经验回放缓冲区模块，支持两种采样策略：

1. 均匀经验回放（Uniform Replay Buffer）
   - 标准 DQN 使用
   - 所有历史经验被等概率随机采样

2. 优先经验回放（Prioritized Experience Replay, PER）【创新点之一】
   - 改进 DQN (PER-DQN) 使用
   - 按照 TD 误差的大小分配采样优先级
   - TD 误差越大 → 该经验被低估得越严重 → 越值得重复学习
   - 同时使用重要性采样权重（IS Weight）修正偏差

PER 核心公式：
    优先级 p_i = |δ_i| + ε
        δ_i : 第 i 条经验的 TD 误差
        ε   : 小常数，防止优先级为零（默认 1e-5）

    采样概率 P(i) = p_i^α / Σ p_j^α
        α   : 优先级指数，0=均匀采样，1=完全按优先级采样（默认 0.6）

    重要性采样权重 w_i = (N * P(i))^(-β) / max_j(w_j)
        β   : IS 修正指数，从初始值线性退火到 1.0（默认初始 0.4）
        N   : 缓冲区当前大小

参考文献：
    Schaul et al., "Prioritized Experience Replay", ICLR 2016.
    https://arxiv.org/abs/1511.05952
"""

import numpy as np
import random
from collections import deque
from typing import Tuple, List


# ============================================================
# 均匀经验回放缓冲区
# ============================================================

class ReplayBuffer:
    """
    标准均匀采样经验回放缓冲区。

    存储智能体与环境交互的历史经验 (s, a, r, s', done)。
    当缓冲区存满时，新经验会覆盖最旧的经验（先进先出）。

    使用方式：
        buf = ReplayBuffer(capacity=10000)
        buf.push(obs, action, reward, next_obs, done)
        batch = buf.sample(batch_size=64)
    """

    def __init__(self, capacity: int = 10000):
        """
        参数：
            capacity : 缓冲区最大容量（条经验数量）
        """
        self.capacity = capacity
        # deque 是双端队列，设置 maxlen 后超出自动删除最旧元素
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """
        将一条经验 (s, a, r, s', done) 存入缓冲区。

        参数：
            state      : 当前状态，shape=(4,)
            action     : 执行的动作（0 或 1）
            reward     : 获得的奖励
            next_state : 执行动作后的新状态，shape=(4,)
            done       : 该步骤是否终止（倒下或超时）
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple:
        """
        从缓冲区中均匀随机采样一个 batch。

        参数：
            batch_size : 采样数量

        返回：
            (states, actions, rewards, next_states, dones) 各为 numpy 数组
        """
        # 随机选取 batch_size 条经验
        batch = random.sample(self.buffer, batch_size)

        # 解包并转换为 numpy 数组，方便后续 PyTorch 处理
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self) -> int:
        """返回当前缓冲区中存储的经验数量。"""
        return len(self.buffer)

    def is_ready(self, batch_size: int) -> bool:
        """判断缓冲区是否已有足够的经验可以开始训练。"""
        return len(self.buffer) >= batch_size


# ============================================================
# 优先经验回放缓冲区（Sum Tree 实现）
# ============================================================

class SumTree:
    """
    线段树（求和树），用于高效地实现优先级采样。

    Sum Tree 是一棵完全二叉树：
      - 叶子节点存储每条经验的优先级 p_i
      - 每个内部节点的值 = 左子树之和 + 右子树之和
      - 根节点的值 = 所有优先级之和 = Σ p_i

    优点：O(log N) 时间复杂度完成采样和更新，比 O(N) 的线性扫描快得多。

    节点编号规则（1-indexed）：
        根节点：index=1
        左子节点：index*2
        右子节点：index*2+1
        父节点：index//2
        叶子节点范围：[capacity, 2*capacity-1]
    """

    def __init__(self, capacity: int):
        self.capacity = capacity          # 叶子节点数 = 经验池容量
        self.tree = np.zeros(2 * capacity)  # 树的总节点数 = 2*capacity
        self.data = [None] * capacity     # 存储实际经验数据
        self.write_ptr = 0                # 写指针（循环覆盖）
        self.size = 0                     # 当前存储的经验数量

    @property
    def total_priority(self) -> float:
        """返回所有优先级之和（根节点的值）。"""
        return self.tree[1]

    def update(self, tree_idx: int, priority: float):
        """
        更新某个叶子节点的优先级，并向上传播更新。

        参数：
            tree_idx : 叶子节点在树中的索引（1-indexed）
            priority : 新的优先级值
        """
        delta = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        # 向上传播：逐层更新父节点
        idx = tree_idx
        while idx > 1:
            idx //= 2
            self.tree[idx] += delta

    def add(self, priority: float, data):
        """
        添加一条新经验，使用写指针循环覆盖旧数据。

        参数：
            priority : 新经验的初始优先级
            data     : 经验数据 (s, a, r, s', done)
        """
        # 叶子节点在树中的索引（capacity 是第一个叶子节点的偏移）
        tree_idx = self.write_ptr + self.capacity
        self.data[self.write_ptr] = data
        self.update(tree_idx, priority)

        # 循环覆盖
        self.write_ptr = (self.write_ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def get_leaf(self, value: float) -> Tuple[int, float, object]:
        """
        根据累积优先级值 value，找到对应的叶子节点（O(log N)）。

        原理：将 [0, total_priority] 均匀分成 N 份，
              value 落在哪个区间就采样哪条经验。

        参数：
            value : 在 [0, total_priority] 范围内的随机值

        返回：
            (tree_idx, priority, data)
        """
        idx = 1  # 从根节点开始
        while idx < self.capacity:
            left = idx * 2
            right = left + 1
            # 如果 value <= 左子树之和，向左走；否则向右走并减去左子树
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right

        # idx 现在是叶子节点在树中的索引
        data_idx = idx - self.capacity
        return idx, self.tree[idx], self.data[data_idx]


class PrioritizedReplayBuffer:
    """
    优先经验回放缓冲区（PER）。

    使用 Sum Tree 数据结构高效实现按优先级采样。
    与均匀采样相比，PER 能让智能体更多地从"难样本"（大 TD 误差）中学习，
    在带约束的非理想环境中，这些难样本往往是小车接近倾倒的临界状态。

    参数说明：
        capacity    : 缓冲区容量
        alpha       : 优先级指数 α，控制优先级的强度
                      α=0 → 均匀采样；α=1 → 完全按优先级
                      推荐值：0.6
        beta_start  : IS 权重修正指数 β 的初始值（推荐 0.4）
        beta_frames : β 从 beta_start 线性增长到 1.0 所需的总步数
        epsilon     : 优先级的最小值，防止优先级为零
    """

    def __init__(
        self,
        capacity: int = 10000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100000,
        epsilon: float = 1e-5
    ):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.epsilon = epsilon
        self.frame = 1  # 用于计算当前 beta 值

        # 记录当前最大优先级（新经验使用此值，保证新经验有机会被采样）
        self._max_priority = 1.0

    @property
    def beta(self) -> float:
        """
        当前的 IS 修正指数 β，随训练进度线性从 beta_start 退火到 1.0。
        β=1 时 IS 权重完全消除优先级偏差。
        """
        return min(
            1.0,
            self.beta_start + (1.0 - self.beta_start) * self.frame / self.beta_frames
        )

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """
        将一条经验存入缓冲区，初始优先级设为当前最大优先级。
        （保证新经验至少被采样一次，获得真实的 TD 误差）
        """
        data = (state, action, reward, next_state, done)
        # 新经验的优先级 = 当前最大优先级（确保新经验有机会被采到）
        self.tree.add(self._max_priority ** self.alpha, data)

    def sample(self, batch_size: int) -> Tuple:
        """
        按优先级采样一个 batch，并返回 IS 权重。

        采样方法（分层采样）：
            将总优先级 [0, total] 均匀切分成 batch_size 段，
            每段内随机取一个值，再用 Sum Tree 查找对应的经验。
            这样既保证了按优先级采样，又避免了重复采样。

        返回：
            states, actions, rewards, next_states, dones : numpy 数组
            weights    : IS 权重数组，shape=(batch_size,)，用于修正梯度
            tree_idxes : 采样到的叶子节点索引，更新优先级时需要
        """
        batch_size = min(batch_size, self.tree.size)

        states, actions, rewards, next_states, dones = [], [], [], [], []
        weights = np.zeros(batch_size, dtype=np.float32)
        tree_idxes = np.zeros(batch_size, dtype=np.int32)

        # 分层采样：将总优先级均匀切分
        segment = self.tree.total_priority / batch_size
        current_beta = self.beta
        self.frame += 1

        # 计算最小概率（用于归一化 IS 权重）
        min_prob = np.min(
            self.tree.tree[self.tree.capacity: self.tree.capacity + self.tree.size]
        ) / self.tree.total_priority
        # 避免除以零
        if min_prob == 0:
            min_prob = 1e-8
        max_weight = (self.tree.size * min_prob) ** (-current_beta)

        for i in range(batch_size):
            # 在第 i 段内随机取值
            low = segment * i
            high = segment * (i + 1)
            value = np.random.uniform(low, high)

            tree_idx, priority, data = self.tree.get_leaf(value)

            # 计算采样概率
            prob = priority / self.tree.total_priority
            prob = max(prob, 1e-8)

            # 计算 IS 权重（归一化）
            weight = (self.tree.size * prob) ** (-current_beta)
            weights[i] = weight / max_weight

            tree_idxes[i] = tree_idx

            if data is not None:
                s, a, r, s_, d = data
                states.append(s)
                actions.append(a)
                rewards.append(r)
                next_states.append(s_)
                dones.append(d)

        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),
            weights,
            tree_idxes,
        )

    def update_priorities(self, tree_idxes: np.ndarray, td_errors: np.ndarray):
        """
        用新的 TD 误差更新对应经验的优先级。

        在每次反向传播后调用，用当前网络计算出的 TD 误差更新优先级。

        参数：
            tree_idxes : 需要更新的叶子节点索引（来自 sample() 的返回值）
            td_errors  : 对应的 TD 误差绝对值
        """
        for idx, error in zip(tree_idxes, td_errors):
            # 优先级 = (|TD误差| + ε)^α
            priority = (abs(float(error)) + self.epsilon) ** self.alpha
            self.tree.update(int(idx), priority)
            # 更新最大优先级记录
            self._max_priority = max(self._max_priority, priority)

    def __len__(self) -> int:
        return self.tree.size

    def is_ready(self, batch_size: int) -> bool:
        return self.tree.size >= batch_size


# ============================================================
# 快速测试
# ============================================================
if __name__ == "__main__":
    print("测试均匀经验回放...")
    buf = ReplayBuffer(capacity=1000)
    for _ in range(100):
        s = np.random.randn(4).astype(np.float32)
        a = np.random.randint(2)
        r = np.random.randn()
        s_ = np.random.randn(4).astype(np.float32)
        d = False
        buf.push(s, a, r, s_, d)

    states, actions, rewards, next_states, dones = buf.sample(32)
    print(f"  均匀采样 batch 形状: states={states.shape}, actions={actions.shape}")

    print("\n测试优先经验回放...")
    per_buf = PrioritizedReplayBuffer(capacity=1000)
    for _ in range(100):
        s = np.random.randn(4).astype(np.float32)
        per_buf.push(s, 0, 1.0, s, False)

    states, actions, rewards, next_states, dones, weights, idxes = per_buf.sample(32)
    print(f"  PER 采样 batch 形状: states={states.shape}, weights={weights.shape}")
    print(f"  IS 权重范围: [{weights.min():.3f}, {weights.max():.3f}]")

    # 模拟更新优先级
    td_errors = np.random.rand(32)
    per_buf.update_priorities(idxes, td_errors)
    print("  优先级更新成功！")
    print("\n经验回放模块测试通过！")
