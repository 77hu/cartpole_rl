"""
main.py
=======
项目统一入口脚本

功能：
    1. 运行单个实验（--exp 1/2/3）
    2. 运行所有实验（--exp all）
    3. 快速演示（--demo）：训练 PER-DQN 并实时渲染

使用方式（在 cartpole_rl 目录下）：

    # 运行实验一（算法对比）
    python main.py --exp 1

    # 运行实验二（消融实验）
    python main.py --exp 2

    # 运行实验三（参数敏感性）
    python main.py --exp 3

    # 运行所有实验（顺序执行）
    python main.py --exp all

    # 快速演示（训练 300 轮 PER-DQN 并展示最终效果）
    python main.py --demo

    # 快速训练测试（少量 episode，验证代码能跑通）
    python main.py --quick-test
"""

import argparse
import sys
import os
import time
import torch

# 解决 Windows Conda 环境下 numpy/torch 的 OpenMP 冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def parse_args():
    parser = argparse.ArgumentParser(
        description="基于强化学习的自平衡小车仿真控制 - 实验入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        choices=["1", "2", "3", "all"],
        help="运行指定实验（1=算法对比, 2=消融, 3=参数敏感性, all=全部）"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="快速演示：训练 PER-DQN 并渲染最终控制效果"
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="快速测试：少量训练验证代码可运行（约1分钟）"
    )
    return parser.parse_args()


def run_demo():
    """
    快速演示：训练 PER-DQN 300 轮，然后渲染测试。
    需要本地有显示器（或虚拟显示器）才能看到渲染画面。
    """
    print("=" * 50)
    print("快速演示模式：PER-DQN 训练 + 渲染")
    print("=" * 50)

    from envs import make_ideal_env
    from agents import PERDQNAgent
    from experiments.train_utils import train_agent, evaluate_agent
    from utils import TrainingLogger

    # 训练
    env = make_ideal_env()
    agent = PERDQNAgent(lr=5e-4, gamma=0.99, eps_decay=200,
                         per_alpha=0.6, per_beta_start=0.4)
    logger = TrainingLogger("PER_DQN", "demo")

    print("\n开始训练（300轮）...")
    train_agent(agent, env, n_episodes=300, logger=logger, print_every=50)
    env.close()

    print("\n训练完成，开始渲染展示...")
    print("（窗口弹出后按 Ctrl+C 退出）")

    try:
        render_env = make_ideal_env(render_mode="human")
        eval_result = evaluate_agent(agent, render_env,
                                      n_eval_episodes=5, verbose=True)
        render_env.close()
        print(f"\n演示完成，平均奖励: {eval_result['mean_reward']:.1f}")
    except Exception as e:
        print(f"渲染失败（可能无显示器）: {e}")
        print("在无显示器环境中无法渲染，请在本地运行。")


def run_quick_test():
    """
    快速测试模式：少量 episode 验证所有代码可以正常运行。
    不关注结果质量，只检查代码不出错。
    """
    print("=" * 50)
    print("快速测试模式（验证代码可运行）")
    print("=" * 50)

    # 显示计算设备
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"  计算设备: GPU ({gpu_name})")
    else:
        print(f"  计算设备: CPU (未检测到 CUDA 设备)")

    from envs import (make_ideal_env, make_delayed_env,
                      make_saturated_env, make_full_constrained_env)
    from agents import PIDAgent, LQRAgent, DQNAgent, PERDQNAgent
    from experiments.train_utils import train_agent, evaluate_agent
    from utils import TrainingLogger

    print("\n[1/4] 测试环境...")
    for name, env_fn in [
        ("理想环境",     make_ideal_env),
        ("延迟环境",     make_delayed_env),
        ("饱和环境",     make_saturated_env),
        ("完全约束环境", make_full_constrained_env),
    ]:
        env = env_fn()
        obs, _ = env.reset()
        for _ in range(10):
            obs, r, done, trunc, _ = env.step(env.action_space.sample())
        env.close()
        print(f"  {name}: ✓")

    print("\n[2/4] 测试经典控制器...")
    env = make_ideal_env()
    for agent_cls, name in [(PIDAgent, "PID"), (LQRAgent, "LQR")]:
        agent = agent_cls()
        res = evaluate_agent(agent, env, n_eval_episodes=5)
        print(f"  {name}: 均值={res['mean_reward']:.1f} ✓")
    env.close()

    print("\n[3/4] 测试 DQN 训练（30 轮）...")
    env = make_ideal_env()
    dqn = DQNAgent(buffer_capacity=500, batch_size=32)
    logger = TrainingLogger("DQN", "test")
    train_agent(dqn, env, n_episodes=30, logger=logger, print_every=30)
    print(f"  DQN 训练: ✓  (最后奖励={logger.rewards[-1]:.0f})")
    env.close()

    print("\n[4/4] 测试 PER-DQN 训练（30 轮）...")
    env = make_ideal_env()
    per_dqn = PERDQNAgent(buffer_capacity=500, batch_size=32)
    logger2 = TrainingLogger("PER_DQN", "test")
    train_agent(per_dqn, env, n_episodes=30, logger=logger2, print_every=30)
    print(f"  PER-DQN 训练: ✓  (最后奖励={logger2.rewards[-1]:.0f})")
    env.close()

    print("\n" + "=" * 50)
    print("快速测试全部通过 ✓")
    print("代码可正常运行，请使用 --exp 1/2/3 运行完整实验。")
    print("=" * 50)


def main():
    args = parse_args()

    if not args.exp and not args.demo and not args.quick_test:
        print(__doc__)
        print("\n请指定运行模式，例如：")
        print("  python main.py --quick-test   （快速验证代码可运行，约1分钟）")
        print("  python main.py --exp 1         （算法对比实验，约10分钟）")
        print("  python main.py --demo          （演示渲染，需要显示器）")
        return

    if args.quick_test:
        run_quick_test()
        return

    if args.demo:
        run_demo()
        return

    # 运行实验
    start_time = time.time()

    if args.exp in ("1", "all"):
        print("\n" + "=" * 60)
        print("开始实验一：算法对比实验")
        from experiments.exp1_comparison import run_experiment
        run_experiment()

    if args.exp in ("2", "all"):
        print("\n" + "=" * 60)
        print("开始实验二：消融实验")
        from experiments.exp2_ablation import run_experiment
        run_experiment()

    if args.exp in ("3", "all"):
        print("\n" + "=" * 60)
        print("开始实验三：参数敏感性实验")
        from experiments.exp3_sensitivity import run_experiment
        run_experiment()

    elapsed = time.time() - start_time
    print(f"\n全部完成！总用时：{elapsed/60:.1f} 分钟")


if __name__ == "__main__":
    main()
