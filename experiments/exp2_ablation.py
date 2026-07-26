"""
exp2_ablation.py
================
实验二：消融实验（Ablation Study）

实验目的：
    验证 PER-DQN 中各个组件（创新模块）对最终性能的贡献，
    通过逐一"去除"某个模块，对比性能下降情况，
    证明每个设计选择都是有意义的。

消融变体设计：
    ┌─────────────────────────────────┬────────────┬──────────┐
    │ 变体名称                        │ 经验回放   │ α 值     │
    ├─────────────────────────────────┼────────────┼──────────┤
    │ PER-DQN（完整版，对照组）       │ 优先采样   │ 0.6      │
    │ w/o PER（均匀采样）             │ 均匀采样   │ 0（DQN）│
    │ Low-α（弱优先级）               │ 优先采样   │ 0.3      │
    │ High-α（强优先级）              │ 优先采样   │ 0.9      │
    │ No β annealing（无 IS 修正）    │ 优先采样   │ 0.6，β固定1.0│
    └─────────────────────────────────┴────────────┴──────────┘

注：w/o PER 即 α=0，等价于标准 DQN，但使用相同的超参数配置，保证公平对比。

评价指标：
    - 最终平均奖励（后100轮测试均值）
    - 收敛速度（达到195步所需的episode数）

运行方式：
    python experiments/exp2_ablation.py
"""

import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs import make_full_constrained_env   # 消融实验在约束环境上做（更有意义）
from agents import DQNAgent, PERDQNAgent
from utils import TrainingLogger, plot_training_curve, plot_ablation_radar
from experiments.train_utils import train_agent, evaluate_agent

LOG_DIR   = "results/logs"
FIG_DIR   = "results/figures"
MODEL_DIR = "results/models"
N_TRAIN   = 600
N_EVAL    = 100


def make_ablation_agent(variant: str) -> object:
    """
    根据变体名称创建对应的消融智能体。

    参数：
        variant : 变体名称，对应下方的设计

    返回：
        agent : 智能体对象
    """
    # 公共超参数（所有变体保持一致，保证公平对比）
    common_kwargs = dict(
        lr=5e-4, gamma=0.99,
        eps_start=1.0, eps_end=0.01, eps_decay=400,
        batch_size=64, buffer_capacity=10000,
        target_update_freq=100,
    )

    if variant == "PER_DQN_full":
        # 完整版 PER-DQN（对照组）
        agent = PERDQNAgent(**common_kwargs,
                             per_alpha=0.6, per_beta_start=0.4,
                             per_beta_frames=100000)
        agent.name = "PER_DQN(完整版)"

    elif variant == "w/o_PER":
        # 去掉优先采样（= 标准 DQN，α=0 退化为均匀采样）
        # 使用相同超参数的 DQNAgent
        agent = DQNAgent(**common_kwargs)
        agent.name = "w/o PER(均匀采样)"

    elif variant == "low_alpha":
        # 弱优先级（α=0.3，接近均匀）
        agent = PERDQNAgent(**common_kwargs,
                             per_alpha=0.3, per_beta_start=0.4,
                             per_beta_frames=100000)
        agent.name = "Low-α(0.3)"

    elif variant == "high_alpha":
        # 强优先级（α=0.9，过于激进的优先采样）
        agent = PERDQNAgent(**common_kwargs,
                             per_alpha=0.9, per_beta_start=0.4,
                             per_beta_frames=100000)
        agent.name = "High-α(0.9)"

    elif variant == "no_beta_anneal":
        # 无 β 退火（β 固定为 0.4，不做 IS 修正）
        # 通过设置 beta_frames=1 让 β 立即变为 1.0
        # 实际上等效于关闭自适应 IS 权重
        agent = PERDQNAgent(**common_kwargs,
                             per_alpha=0.6, per_beta_start=1.0,
                             per_beta_frames=1)  # β 不退火，固定为1.0
        agent.name = "No-β退火"

    else:
        raise ValueError(f"未知变体: {variant}")

    return agent


def run_experiment():
    """运行消融实验。"""

    print("=" * 60)
    print("实验二：消融实验（约束环境）")
    print("=" * 60)

    os.makedirs(LOG_DIR,   exist_ok=True)
    os.makedirs(FIG_DIR,   exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 定义所有消融变体
    variants = [
        "PER_DQN_full",    # 完整版（对照组，放第一位）
        "w/o_PER",         # 去掉优先采样
        "low_alpha",       # 弱优先级
        "high_alpha",      # 强优先级
        "no_beta_anneal",  # 无 IS 修正
    ]

    all_loggers = {}     # {显示名: TrainingLogger}
    all_eval    = {}     # {显示名: eval_results}

    for variant in variants:
        agent = make_ablation_agent(variant)
        display_name = agent.name
        print(f"\n[变体] {display_name}")

        # 在约束环境中训练
        env = make_full_constrained_env()
        logger = TrainingLogger(display_name, "constrained")

        logger = train_agent(
            agent, env,
            n_episodes=N_TRAIN,
            logger=logger,
            print_every=150
        )

        # 评估
        eval_result = evaluate_agent(agent, env, n_eval_episodes=N_EVAL)
        all_loggers[display_name] = logger
        all_eval[display_name]    = eval_result

        # 保存日志
        safe_name = display_name.replace("/", "_").replace("(", "").replace(")", "")
        logger.save_csv(f"{LOG_DIR}/exp2_{safe_name}.csv")

        summary = logger.get_summary()
        print(f"  评估均值: {eval_result['mean_reward']:.1f}  "
              f"成功率: {eval_result['success_rate']*100:.1f}%  "
              f"收敛点: {summary.get('convergence_episode', '未收敛')}")

        env.close()

    # --------------------------------------------------------
    # 可视化
    # --------------------------------------------------------
    print("\n【生成消融实验图表】")

    # 训练曲线
    plot_training_curve(
        all_loggers,
        f"{FIG_DIR}/exp2_ablation_training_curve.png",
        title="消融实验训练曲线（约束环境）"
    )

    # 消融柱状图（横向对比各变体最终性能）
    ablation_rewards = {name: res["mean_reward"] for name, res in all_eval.items()}
    plot_ablation_radar(
        ablation_rewards,
        f"{FIG_DIR}/exp2_ablation_bar.png",
        title="消融实验性能对比（约束环境）"
    )

    # 保存数值结果
    ablation_summary = {}
    for name, res in all_eval.items():
        conv_ep = all_loggers[name].get_summary().get("convergence_episode", -1)
        ablation_summary[name] = {
            "mean_reward":         res["mean_reward"],
            "std_reward":          res["std_reward"],
            "success_rate":        res["success_rate"],
            "convergence_episode": conv_ep,
        }
    with open(f"{LOG_DIR}/exp2_ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(ablation_summary, f, indent=2, ensure_ascii=False)

    # --------------------------------------------------------
    # 打印汇总表格
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("实验二 消融实验结果汇总（约束环境）")
    print("=" * 60)
    full_reward = all_eval[all_loggers[next(iter(all_loggers))].agent_name
                           if False else "PER_DQN(完整版)"]["mean_reward"]
    print(f"\n{'变体':<25} {'均值':>10} {'成功率':>10} {'性能变化':>12}")
    print("-" * 60)
    for name, res in all_eval.items():
        delta = res["mean_reward"] - full_reward
        delta_str = f"{delta:+.1f}"
        print(f"{name:<25} {res['mean_reward']:>9.1f}  "
              f"{res['success_rate']*100:>8.1f}%  {delta_str:>11}")
    print("=" * 60)
    print(f"\n结果已保存至 {LOG_DIR}/ 和 {FIG_DIR}/")


if __name__ == "__main__":
    run_experiment()
