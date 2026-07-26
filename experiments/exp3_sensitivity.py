"""
exp3_sensitivity.py
===================
实验三：参数敏感性实验

实验目的：
    分析关键参数对 PER-DQN 性能的影响规律，
    为工程应用中的参数选择提供量化依据。

    "参数敏感性"回答的问题：
        如果我把参数 X 改大/改小，性能会怎么变？
        最优参数范围在哪里？
        哪些参数对性能影响最大（高敏感），哪些影响不大（低敏感）？

实验分三组：

    第1组：环境约束参数敏感性
        变量 A：执行器延迟 τ（0, 0.05, 0.10, 0.15, 0.20 秒）
        变量 B：力饱和阈值 F_max（4, 6, 8, 10 牛顿）
        固定：PER-DQN 使用默认超参数
        目标：分析约束程度对 RL 控制性能的影响

    第2组：PER 核心参数敏感性
        变量 C：优先级指数 α（0.2, 0.4, 0.6, 0.8）
        变量 D：折扣因子 γ（0.90, 0.95, 0.97, 0.99）
        固定：约束环境（τ=0.1, F_max=8N）

    第3组：网络超参数敏感性
        变量 E：学习率 lr（1e-4, 5e-4, 1e-3, 5e-3）
        变量 F：目标网络更新频率（50, 100, 200, 500 步）

每组实验：每个参数值训练一次（400 episode），测试100次取均值。

运行方式：
    python experiments/exp3_sensitivity.py

注意：此实验运行时间较长（约 20~40 分钟），
      可以修改下方 N_TRAIN 减小训练轮数以加快速度（精度会下降）。
"""

import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs import make_delayed_env, make_saturated_env, CartPoleConstrainedEnv
from agents import PERDQNAgent
from utils import plot_sensitivity_heatmap, TrainingLogger
from experiments.train_utils import train_agent, evaluate_agent

LOG_DIR = "results/logs"
FIG_DIR = "results/figures"
N_TRAIN = 400    # 每个参数值的训练轮数（可减小以加速）
N_EVAL  = 100    # 每次测试轮数


def run_single_config(env_factory, agent_kwargs: dict,
                      n_train: int = N_TRAIN) -> float:
    """
    使用给定配置训练并评估一次 PER-DQN，返回测试均值。

    参数：
        env_factory  : 无参可调用，返回一个环境实例
        agent_kwargs : PERDQNAgent 的构造参数字典
        n_train      : 训练轮数

    返回：
        mean_reward : 测试平均奖励（越高越好）
    """
    env = env_factory()
    agent = PERDQNAgent(**agent_kwargs)
    logger = TrainingLogger(agent.name, "sensitivity")

    train_agent(agent, env, n_episodes=n_train,
                logger=logger, print_every=n_train + 1)  # 不打印中间进度

    eval_result = evaluate_agent(agent, env, n_eval_episodes=N_EVAL)
    env.close()
    return eval_result["mean_reward"]


# 默认 PER-DQN 超参数（用于对照）
DEFAULT_KWARGS = dict(
    lr=5e-4, gamma=0.99,
    eps_start=1.0, eps_end=0.01, eps_decay=300,
    batch_size=64, buffer_capacity=10000,
    target_update_freq=100,
    per_alpha=0.6, per_beta_start=0.4,
)


def group1_environment_constraints():
    """第1组：环境约束参数敏感性实验。"""
    print("\n【第1组：环境约束参数敏感性】")
    results_1 = {}

    # ----- 变量 A：延迟 τ -----
    tau_values = [0.0, 0.05, 0.10, 0.15, 0.20]
    rewards_tau = []
    print("  扫描延迟 τ:", tau_values)
    for tau in tau_values:
        env_fn = lambda t=tau: CartPoleConstrainedEnv(
            tau_delay=t, force_max=10.0, obs_noise_std=0.0
        )
        r = run_single_config(env_fn, DEFAULT_KWARGS)
        rewards_tau.append(r)
        print(f"    τ={tau:.2f}s → 均值奖励={r:.1f}")

    plot_sensitivity_heatmap(
        tau_values, rewards_tau,
        param_name="执行器延迟 τ (s)",
        metric_name="平均奖励",
        save_path=f"{FIG_DIR}/exp3_sensitivity_tau.png"
    )
    results_1["tau_delay"] = {"params": tau_values, "rewards": rewards_tau}

    # ----- 变量 B：力饱和 F_max -----
    fmax_values = [4.0, 6.0, 8.0, 10.0]
    rewards_fmax = []
    print("\n  扫描力饱和 F_max:", fmax_values)
    for fmax in fmax_values:
        env_fn = lambda f=fmax: CartPoleConstrainedEnv(
            tau_delay=0.0, force_max=f, obs_noise_std=0.0
        )
        r = run_single_config(env_fn, DEFAULT_KWARGS)
        rewards_fmax.append(r)
        print(f"    F_max={fmax:.1f}N → 均值奖励={r:.1f}")

    plot_sensitivity_heatmap(
        fmax_values, rewards_fmax,
        param_name="力饱和阈值 F_max (N)",
        metric_name="平均奖励",
        save_path=f"{FIG_DIR}/exp3_sensitivity_fmax.png"
    )
    results_1["force_max"] = {"params": fmax_values, "rewards": rewards_fmax}

    return results_1


def group2_per_hyperparams():
    """第2组：PER 核心参数敏感性（在约束环境上）。"""
    print("\n【第2组：PER 核心参数敏感性（约束环境：τ=0.1, F=8N）】")
    results_2 = {}

    # 约束环境工厂
    const_env_fn = lambda: CartPoleConstrainedEnv(
        tau_delay=0.1, force_max=8.0, obs_noise_std=0.0
    )

    # ----- 变量 C：α（优先级指数）-----
    alpha_values = [0.2, 0.4, 0.6, 0.8]
    rewards_alpha = []
    print("  扫描 α（优先级指数）:", alpha_values)
    for alpha in alpha_values:
        kwargs = {**DEFAULT_KWARGS, "per_alpha": alpha}
        r = run_single_config(const_env_fn, kwargs)
        rewards_alpha.append(r)
        print(f"    α={alpha:.1f} → 均值奖励={r:.1f}")

    plot_sensitivity_heatmap(
        alpha_values, rewards_alpha,
        param_name="PER 优先级指数 α",
        metric_name="平均奖励",
        save_path=f"{FIG_DIR}/exp3_sensitivity_alpha.png"
    )
    results_2["per_alpha"] = {"params": alpha_values, "rewards": rewards_alpha}

    # ----- 变量 D：γ（折扣因子）-----
    gamma_values = [0.90, 0.95, 0.97, 0.99]
    rewards_gamma = []
    print("\n  扫描 γ（折扣因子）:", gamma_values)
    for gamma in gamma_values:
        kwargs = {**DEFAULT_KWARGS, "gamma": gamma}
        r = run_single_config(const_env_fn, kwargs)
        rewards_gamma.append(r)
        print(f"    γ={gamma:.2f} → 均值奖励={r:.1f}")

    plot_sensitivity_heatmap(
        gamma_values, rewards_gamma,
        param_name="折扣因子 γ",
        metric_name="平均奖励",
        save_path=f"{FIG_DIR}/exp3_sensitivity_gamma.png"
    )
    results_2["gamma"] = {"params": gamma_values, "rewards": rewards_gamma}

    return results_2


def group3_network_hyperparams():
    """第3组：网络超参数敏感性（在约束环境上）。"""
    print("\n【第3组：网络超参数敏感性（约束环境：τ=0.1, F=8N）】")
    results_3 = {}

    const_env_fn = lambda: CartPoleConstrainedEnv(
        tau_delay=0.1, force_max=8.0, obs_noise_std=0.0
    )

    # ----- 变量 E：学习率 lr -----
    lr_values = [1e-4, 5e-4, 1e-3, 5e-3]
    rewards_lr = []
    print("  扫描学习率 lr:", lr_values)
    for lr in lr_values:
        kwargs = {**DEFAULT_KWARGS, "lr": lr}
        r = run_single_config(const_env_fn, kwargs)
        rewards_lr.append(r)
        print(f"    lr={lr:.0e} → 均值奖励={r:.1f}")

    plot_sensitivity_heatmap(
        [f"{lr:.0e}" for lr in lr_values], rewards_lr,
        param_name="学习率 lr",
        metric_name="平均奖励",
        save_path=f"{FIG_DIR}/exp3_sensitivity_lr.png"
    )
    results_3["lr"] = {"params": lr_values, "rewards": rewards_lr}

    # ----- 变量 F：目标网络更新频率 -----
    update_freqs = [50, 100, 200, 500]
    rewards_freq = []
    print("\n  扫描目标网络更新频率（步）:", update_freqs)
    for freq in update_freqs:
        kwargs = {**DEFAULT_KWARGS, "target_update_freq": freq}
        r = run_single_config(const_env_fn, kwargs)
        rewards_freq.append(r)
        print(f"    freq={freq} → 均值奖励={r:.1f}")

    plot_sensitivity_heatmap(
        update_freqs, rewards_freq,
        param_name="目标网络更新频率 (步)",
        metric_name="平均奖励",
        save_path=f"{FIG_DIR}/exp3_sensitivity_target_freq.png"
    )
    results_3["target_update_freq"] = {"params": update_freqs, "rewards": rewards_freq}

    return results_3


def run_experiment():
    """运行完整的参数敏感性实验。"""

    print("=" * 60)
    print("实验三：参数敏感性实验")
    print(f"（每组配置训练 {N_TRAIN} 轮，测试 {N_EVAL} 轮）")
    print("=" * 60)
    print(f"注意：实验较耗时，可修改脚本顶部的 N_TRAIN 减小训练轮数加速。\n")

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    results = {}

    # 运行三组实验
    results["group1_env_constraints"] = group1_environment_constraints()
    results["group2_per_hyperparams"]  = group2_per_hyperparams()
    results["group3_network_hyperparams"] = group3_network_hyperparams()

    # 保存所有数值结果
    with open(f"{LOG_DIR}/exp3_sensitivity_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 打印最终发现（最优参数）
    print("\n" + "=" * 60)
    print("实验三 参数敏感性分析 - 最优参数推荐")
    print("=" * 60)

    for group_name, group_data in results.items():
        print(f"\n[{group_name}]")
        for param_name, data in group_data.items():
            best_idx = int(np.argmax(data["rewards"]))
            best_param = data["params"][best_idx]
            best_reward = data["rewards"][best_idx]
            print(f"  {param_name}: 最优值={best_param}, 对应奖励={best_reward:.1f}")

    print(f"\n所有图表已保存至 {FIG_DIR}/")
    print(f"数值结果已保存至 {LOG_DIR}/exp3_sensitivity_results.json")


if __name__ == "__main__":
    run_experiment()
