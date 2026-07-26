"""
exp1_comparison.py
==================
实验一：算法对比实验

实验目的：
    对比四种控制算法（PID / LQR / DQN / PER-DQN）在两种环境下的性能，
    验证强化学习方法相对于经典控制方法的优势，
    以及 PER-DQN 相对于标准 DQN 的改进效果。

实验设计：
    算法：PID、LQR、DQN、PER-DQN（共 4 种）
    环境：
        (A) 理想环境（无约束，作为基线）
        (B) 约束环境（执行器延迟 τ=0.1s + 力饱和 F_max=8N）
    每种 RL 算法训练 600 个 episode
    训练完成后，每种算法测试 100 个 episode 取平均性能

评价指标：
    - 最终平均奖励（后100个测试 episode 的均值）
    - 奖励标准差（稳定性）
    - 平衡成功率（奖励 >= 195 的比例）
    - RL 算法的收敛速度（首次连续20轮均值 >= 195 的 episode 编号）

运行方式：
    cd cartpole_rl
    python experiments/exp1_comparison.py

输出：
    results/logs/    : 各算法的训练日志 CSV
    results/figures/ : 训练曲线图、性能对比柱状图、状态轨迹图
    results/models/  : 训练好的 RL 模型权重

预计运行时间：约 5~10 分钟（取决于硬件）
"""

import sys
import os
import json
import numpy as np

# 将项目根目录加入路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs import make_ideal_env, make_full_constrained_env
from agents import PIDAgent, LQRAgent, DQNAgent, PERDQNAgent
from utils import (
    TrainingLogger,
    plot_training_curve,
    plot_comparison_bar,
    plot_state_trajectory,
)
from experiments.train_utils import train_agent, evaluate_agent, run_episode_with_states

# 结果保存路径
LOG_DIR    = "results/logs"
FIG_DIR    = "results/figures"
MODEL_DIR  = "results/models"

# 训练参数
N_TRAIN_EPISODES = 600   # RL 算法训练轮数
N_EVAL_EPISODES  = 100   # 评估轮数


def run_experiment():
    """运行完整的算法对比实验。"""

    print("=" * 60)
    print("实验一：算法对比实验")
    print("=" * 60)

    # 创建结果目录
    os.makedirs(LOG_DIR,   exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # --------------------------------------------------------
    # 阶段 1：理想环境实验
    # --------------------------------------------------------
    print("\n【阶段 A：理想环境（无约束）】")
    results_ideal = {}
    loggers_ideal = {}

    # ---- PID ----
    print("\n[1/4] 评估 PID 控制器...")
    env_pid = make_ideal_env()
    pid = PIDAgent()
    pid_eval = evaluate_agent(pid, env_pid, n_eval_episodes=N_EVAL_EPISODES)
    results_ideal["PID"] = pid_eval
    # PID 没有训练过程，用恒定奖励填充日志（仅作可视化占位）
    logger_pid = TrainingLogger("PID", "ideal")
    for i in range(1, N_TRAIN_EPISODES + 1):
        logger_pid.log_episode(i, pid_eval["mean_reward"], int(pid_eval["mean_reward"]))
    loggers_ideal["PID"] = logger_pid
    print(f"  平均奖励: {pid_eval['mean_reward']:.1f} ± {pid_eval['std_reward']:.1f}")
    env_pid.close()

    # ---- LQR ----
    print("\n[2/4] 评估 LQR 控制器...")
    env_lqr = make_ideal_env()
    lqr = LQRAgent()
    lqr_eval = evaluate_agent(lqr, env_lqr, n_eval_episodes=N_EVAL_EPISODES)
    results_ideal["LQR"] = lqr_eval
    logger_lqr = TrainingLogger("LQR", "ideal")
    for i in range(1, N_TRAIN_EPISODES + 1):
        logger_lqr.log_episode(i, lqr_eval["mean_reward"], int(lqr_eval["mean_reward"]))
    loggers_ideal["LQR"] = logger_lqr
    print(f"  平均奖励: {lqr_eval['mean_reward']:.1f} ± {lqr_eval['std_reward']:.1f}")
    env_lqr.close()

    # ---- 标准 DQN ----
    print("\n[3/4] 训练标准 DQN...")
    env_dqn = make_ideal_env()
    dqn = DQNAgent(
        lr=5e-4, gamma=0.99,
        eps_start=1.0, eps_end=0.01, eps_decay=400,
        batch_size=64, buffer_capacity=10000,
        target_update_freq=100
    )
    logger_dqn = TrainingLogger("DQN", "ideal")
    logger_dqn = train_agent(dqn, env_dqn, n_episodes=N_TRAIN_EPISODES,
                              logger=logger_dqn, print_every=100)
    dqn_eval = evaluate_agent(dqn, env_dqn, n_eval_episodes=N_EVAL_EPISODES)
    results_ideal["DQN"] = dqn_eval
    loggers_ideal["DQN"] = logger_dqn
    dqn.save_model(f"{MODEL_DIR}/dqn_ideal.pth")
    logger_dqn.save_csv(f"{LOG_DIR}/dqn_ideal.csv")
    print(f"  评估平均奖励: {dqn_eval['mean_reward']:.1f} ± {dqn_eval['std_reward']:.1f}")
    env_dqn.close()

    # ---- PER-DQN ----
    print("\n[4/4] 训练 PER-DQN...")
    env_per = make_ideal_env()
    per_dqn = PERDQNAgent(
        lr=5e-4, gamma=0.99,
        eps_start=1.0, eps_end=0.01, eps_decay=400,
        batch_size=64, buffer_capacity=10000,
        target_update_freq=100,
        per_alpha=0.6, per_beta_start=0.4
    )
    logger_per = TrainingLogger("PER_DQN", "ideal")
    logger_per = train_agent(per_dqn, env_per, n_episodes=N_TRAIN_EPISODES,
                              logger=logger_per, print_every=100)
    per_eval = evaluate_agent(per_dqn, env_per, n_eval_episodes=N_EVAL_EPISODES)
    results_ideal["PER_DQN"] = per_eval
    loggers_ideal["PER_DQN"] = logger_per
    per_dqn.save_model(f"{MODEL_DIR}/per_dqn_ideal.pth")
    logger_per.save_csv(f"{LOG_DIR}/per_dqn_ideal.csv")
    print(f"  评估平均奖励: {per_eval['mean_reward']:.1f} ± {per_eval['std_reward']:.1f}")
    env_per.close()

    # --------------------------------------------------------
    # 阶段 2：约束环境实验
    # --------------------------------------------------------
    print("\n【阶段 B：约束环境（延迟0.1s + 饱和8N）】")
    results_const = {}
    loggers_const = {}

    # ---- PID（约束环境）----
    print("\n[1/4] 评估 PID（约束环境）...")
    env_c = make_full_constrained_env()
    pid_c = PIDAgent()
    pid_c_eval = evaluate_agent(pid_c, env_c, n_eval_episodes=N_EVAL_EPISODES)
    results_const["PID"] = pid_c_eval
    print(f"  平均奖励: {pid_c_eval['mean_reward']:.1f} ± {pid_c_eval['std_reward']:.1f}")
    env_c.close()

    # ---- LQR（约束环境）----
    print("\n[2/4] 评估 LQR（约束环境）...")
    env_c = make_full_constrained_env()
    lqr_c = LQRAgent()
    lqr_c_eval = evaluate_agent(lqr_c, env_c, n_eval_episodes=N_EVAL_EPISODES)
    results_const["LQR"] = lqr_c_eval
    print(f"  平均奖励: {lqr_c_eval['mean_reward']:.1f} ± {lqr_c_eval['std_reward']:.1f}")
    env_c.close()

    # ---- DQN（约束环境，重新训练）----
    print("\n[3/4] 训练 DQN（约束环境）...")
    env_c = make_full_constrained_env()
    dqn_c = DQNAgent(lr=5e-4, gamma=0.99, eps_decay=400,
                      buffer_capacity=10000, target_update_freq=100)
    logger_dqn_c = TrainingLogger("DQN", "constrained")
    train_agent(dqn_c, env_c, n_episodes=N_TRAIN_EPISODES,
                logger=logger_dqn_c, print_every=100)
    dqn_c_eval = evaluate_agent(dqn_c, env_c, n_eval_episodes=N_EVAL_EPISODES)
    results_const["DQN"] = dqn_c_eval
    loggers_const["DQN"] = logger_dqn_c
    dqn_c.save_model(f"{MODEL_DIR}/dqn_constrained.pth")
    logger_dqn_c.save_csv(f"{LOG_DIR}/dqn_constrained.csv")
    print(f"  评估平均奖励: {dqn_c_eval['mean_reward']:.1f}")
    env_c.close()

    # ---- PER-DQN（约束环境，重新训练）----
    print("\n[4/4] 训练 PER-DQN（约束环境）...")
    env_c = make_full_constrained_env()
    per_c = PERDQNAgent(lr=5e-4, gamma=0.99, eps_decay=400,
                         buffer_capacity=10000, target_update_freq=100,
                         per_alpha=0.6, per_beta_start=0.4)
    logger_per_c = TrainingLogger("PER_DQN", "constrained")
    train_agent(per_c, env_c, n_episodes=N_TRAIN_EPISODES,
                logger=logger_per_c, print_every=100)
    per_c_eval = evaluate_agent(per_c, env_c, n_eval_episodes=N_EVAL_EPISODES)
    results_const["PER_DQN"] = per_c_eval
    loggers_const["PER_DQN"] = logger_per_c
    per_c.save_model(f"{MODEL_DIR}/per_dqn_constrained.pth")
    logger_per_c.save_csv(f"{LOG_DIR}/per_dqn_constrained.csv")
    print(f"  评估平均奖励: {per_c_eval['mean_reward']:.1f}")
    env_c.close()

    # --------------------------------------------------------
    # 结果可视化与保存
    # --------------------------------------------------------
    print("\n【生成实验图表】")

    # 训练曲线（仅 RL 算法）
    rl_loggers_ideal = {k: v for k, v in loggers_ideal.items() if k in ["DQN", "PER_DQN"]}
    rl_loggers_const = {k: v for k, v in loggers_const.items()}
    plot_training_curve(rl_loggers_ideal,
                        f"{FIG_DIR}/exp1_training_curve_ideal.png",
                        title="算法训练曲线（理想环境）")
    plot_training_curve(rl_loggers_const,
                        f"{FIG_DIR}/exp1_training_curve_constrained.png",
                        title="算法训练曲线（约束环境）")

    # 性能对比柱状图
    summary_ideal = {k: {
        "final_avg_reward":   v["mean_reward"],
        "convergence_episode": logger_dqn.get_summary().get("convergence_episode", -1) if k == "DQN"
                               else logger_per.get_summary().get("convergence_episode", -1) if k == "PER_DQN"
                               else -1,
        "total_episodes": N_TRAIN_EPISODES
    } for k, v in results_ideal.items()}
    plot_comparison_bar(summary_ideal,
                        f"{FIG_DIR}/exp1_comparison_bar_ideal.png",
                        title="算法性能对比（理想环境）")

    summary_const = {k: {
        "final_avg_reward":   v["mean_reward"],
        "convergence_episode": logger_dqn_c.get_summary().get("convergence_episode", -1) if k == "DQN"
                               else logger_per_c.get_summary().get("convergence_episode", -1) if k == "PER_DQN"
                               else -1,
        "total_episodes": N_TRAIN_EPISODES
    } for k, v in results_const.items()}
    plot_comparison_bar(summary_const,
                        f"{FIG_DIR}/exp1_comparison_bar_constrained.png",
                        title="算法性能对比（约束环境）")

    # 状态轨迹对比（理想环境，固定初始状态测试）
    env_traj = make_ideal_env()
    traj_dict = {}
    for name, agent in [("PID", pid), ("LQR", lqr), ("DQN", dqn), ("PER_DQN", per_dqn)]:
        states, _ = run_episode_with_states(agent, env_traj, seed=99)
        traj_dict[name] = states
    env_traj.close()
    plot_state_trajectory(traj_dict,
                          f"{FIG_DIR}/exp1_state_trajectory.png",
                          title="各算法状态轨迹对比（理想环境）")

    # 保存数值结果为 JSON
    all_results = {
        "ideal":       {k: {m: v[m] for m in ["mean_reward", "std_reward", "success_rate"]}
                        for k, v in results_ideal.items()},
        "constrained": {k: {m: v[m] for m in ["mean_reward", "std_reward", "success_rate"]}
                        for k, v in results_const.items()},
    }
    with open(f"{LOG_DIR}/exp1_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # --------------------------------------------------------
    # 打印汇总表格
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("实验一 结果汇总")
    print("=" * 60)
    print(f"\n{'算法':<10} {'理想环境':>15} {'约束环境':>15} {'成功率(理想)':>15}")
    print("-" * 60)
    for name in ["PID", "LQR", "DQN", "PER_DQN"]:
        ideal_r  = results_ideal[name]["mean_reward"]
        const_r  = results_const.get(name, {}).get("mean_reward", 0)
        ideal_sr = results_ideal[name]["success_rate"] * 100
        print(f"{name:<10} {ideal_r:>14.1f}  {const_r:>14.1f}  {ideal_sr:>13.1f}%")
    print("=" * 60)
    print(f"\n所有结果已保存至 {LOG_DIR}/ 和 {FIG_DIR}/")


if __name__ == "__main__":
    run_experiment()
