"""
train_utils.py
==============
训练与评估的公共工具函数。

提供：
    - train_agent()   : 通用训练函数（RL 智能体）
    - evaluate_agent(): 通用测试函数（所有算法，含 PID/LQR）
    - run_episode()   : 执行单个 episode 并收集状态轨迹

这些函数被三个实验脚本共用，避免重复代码。
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import TrainingLogger


def train_agent(
    agent,
    env,
    n_episodes: int = 600,
    max_steps:  int = 500,
    print_every: int = 50,
    logger: TrainingLogger = None
) -> TrainingLogger:
    """
    通用 RL 智能体训练函数（适用于 DQNAgent 和 PERDQNAgent）。

    训练流程（每个 episode）：
        重置环境 → 循环执行动作 → 存储经验 → 训练网络 → 记录日志

    参数：
        agent      : RL 智能体（DQNAgent 或 PERDQNAgent），需实现以下方法：
                     select_action(), store_experience(), train_step(), end_episode()
        env        : CartPole 仿真环境（原版或约束版）
        n_episodes : 训练总 episode 数
        max_steps  : 每个 episode 最大步数
        print_every: 每隔多少 episode 打印一次进度
        logger     : 可选，传入已有的 logger；若为 None 则自动创建

    返回：
        logger : 训练日志（包含每 episode 的奖励、步数、损失等）
    """
    if logger is None:
        logger = TrainingLogger(
            agent_name=agent.name,
            env_name=getattr(env, "spec", None) and env.spec.id or "custom_env"
        )

    for episode in range(1, n_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0.0
        episode_loss   = 0.0
        loss_count     = 0

        for step in range(max_steps):
            # 1. 选择动作（训练模式，含随机探索）
            action = agent.select_action(state, training=True)

            # 2. 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # 3. 存储经验
            agent.store_experience(state, action, reward, next_state, done)

            # 4. 执行一步网络训练
            loss = agent.train_step()
            if loss > 0:
                episode_loss += loss
                loss_count   += 1

            episode_reward += reward
            state = next_state

            if done:
                break

        # 5. episode 结束，更新 epsilon
        agent.end_episode()

        avg_loss = episode_loss / max(loss_count, 1)

        # 6. 记录日志
        logger.log_episode(
            episode=episode,
            reward=episode_reward,
            steps=step + 1,
            loss=avg_loss,
            avg_q=agent.last_avg_q if hasattr(agent, "last_avg_q") else 0.0,
            epsilon=agent.epsilon if hasattr(agent, "epsilon") else 0.0,
        )

        # 7. 打印进度
        if episode % print_every == 0:
            recent_rewards = logger.rewards[-print_every:]
            avg_r = np.mean(recent_rewards)
            eps_str = f"  ε={agent.epsilon:.3f}" if hasattr(agent, "epsilon") else ""
            print(
                f"  Episode {episode:4d}/{n_episodes} | "
                f"近{print_every}轮平均奖励: {avg_r:6.1f} | "
                f"Loss: {avg_loss:.4f}{eps_str}"
            )

    return logger


def evaluate_agent(
    agent,
    env,
    n_eval_episodes: int = 100,
    max_steps:       int = 500,
    verbose:         bool = False
) -> dict:
    """
    评估智能体在给定环境中的性能（测试模式，不探索）。

    适用于所有类型的 agent（PID、LQR、DQN、PER_DQN），
    只要实现了 select_action(state, training=False) 接口。

    参数：
        agent          : 被评估的智能体
        env            : 测试环境
        n_eval_episodes: 评估的 episode 数（越多结果越稳定）
        max_steps      : 每个 episode 的最大步数
        verbose        : 是否打印每轮结果

    返回：
        results : 评估结果字典
            {
                "mean_reward"    : 平均奖励,
                "std_reward"     : 奖励标准差,
                "max_reward"     : 最高单轮奖励,
                "min_reward"     : 最低单轮奖励,
                "success_rate"   : 成功率（奖励>=195的比例）,
                "all_rewards"    : 所有单轮奖励列表
            }
    """
    rewards = []
    for ep in range(n_eval_episodes):
        state, _ = env.reset(seed=ep)   # 固定 seed 保证可重复性
        ep_reward = 0.0

        for step in range(max_steps):
            # 测试模式：关闭随机探索
            if hasattr(agent, "select_action"):
                action = agent.select_action(state, training=False)
            else:
                action = agent.select_action(state)

            state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            if terminated or truncated:
                break

        rewards.append(ep_reward)
        if verbose:
            print(f"    Eval Episode {ep+1}: 奖励={ep_reward:.0f}")

    rewards = np.array(rewards)
    return {
        "mean_reward":  float(np.mean(rewards)),
        "std_reward":   float(np.std(rewards)),
        "max_reward":   float(np.max(rewards)),
        "min_reward":   float(np.min(rewards)),
        "success_rate": float(np.mean(rewards >= 195.0)),  # 195步以上算成功
        "all_rewards":  rewards.tolist(),
    }


def run_episode_with_states(
    agent,
    env,
    max_steps: int = 500,
    seed: int = 0
) -> tuple:
    """
    执行单个 episode 并记录完整的状态轨迹（用于可视化）。

    参数：
        agent    : 被评估的智能体
        env      : 测试环境
        max_steps: 最大步数
        seed     : 随机种子

    返回：
        (states_array, total_reward)
        states_array : shape=(T, 4) 的状态轨迹数组
        total_reward : 该 episode 的总奖励
    """
    state, _ = env.reset(seed=seed)
    states = [state.copy()]
    total_reward = 0.0

    for _ in range(max_steps):
        action = agent.select_action(state, training=False) if hasattr(agent, "select_action") else agent.select_action(state)
        state, reward, terminated, truncated, _ = env.step(action)
        states.append(state.copy())
        total_reward += reward
        if terminated or truncated:
            break

    return np.array(states), total_reward
