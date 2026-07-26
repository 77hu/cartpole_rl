"""
logger.py + plot.py（合并在一个文件）
=====================================
训练日志记录与结果可视化工具。

功能：
  - TrainingLogger  : 记录每个 episode 的奖励、步数、损失等数据
  - 结果保存为 CSV，方便后续分析
  - 提供多种绘图函数（训练曲线、对比柱状图、参数敏感性热力图等）

使用方式：
    logger = TrainingLogger(agent_name="DQN", env_name="ideal")
    logger.log_episode(episode=1, reward=50.0, steps=50, loss=0.03)
    logger.save("results/logs/dqn_ideal.csv")
    plot_training_curve("results/logs/dqn_ideal.csv")
"""

import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")   # 无显示器时使用非交互后端
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from typing import List, Dict, Optional


# ============================================================
# 训练日志记录器
# ============================================================

class TrainingLogger:
    """
    训练过程日志记录器。

    记录每个 episode 的：
        - episode 编号
        - 总奖励（存活步数）
        - 存活步数
        - 平均 Q 值
        - 平均损失
        - epsilon（探索率）
    """

    def __init__(self, agent_name: str, env_name: str):
        """
        参数：
            agent_name : 算法名称（如 "DQN", "PER_DQN"）
            env_name   : 环境名称（如 "ideal", "delay_0.1"）
        """
        self.agent_name = agent_name
        self.env_name = env_name

        # 存储每个 episode 的数据
        self.episodes: List[int] = []
        self.rewards: List[float] = []
        self.steps: List[int] = []
        self.losses: List[float] = []
        self.avg_q_values: List[float] = []
        self.epsilons: List[float] = []

        # 移动平均窗口
        self._window = 50

    def log_episode(
        self,
        episode: int,
        reward: float,
        steps: int,
        loss: float = 0.0,
        avg_q: float = 0.0,
        epsilon: float = 0.0
    ):
        """记录一个 episode 的数据。"""
        self.episodes.append(episode)
        self.rewards.append(reward)
        self.steps.append(steps)
        self.losses.append(loss)
        self.avg_q_values.append(avg_q)
        self.epsilons.append(epsilon)

    def get_moving_average(self, data: List[float], window: int = None) -> np.ndarray:
        """计算移动平均，用于平滑训练曲线。"""
        if window is None:
            window = self._window
        arr = np.array(data, dtype=np.float32)
        if len(arr) < window:
            return arr
        # 使用卷积计算移动平均
        kernel = np.ones(window) / window
        return np.convolve(arr, kernel, mode="valid")

    def get_summary(self) -> Dict:
        """返回训练摘要统计数据。"""
        if not self.rewards:
            return {}
        rewards = np.array(self.rewards)
        # 取后 100 个 episode 的平均作为最终性能
        last_n = min(100, len(rewards))
        return {
            "agent": self.agent_name,
            "env": self.env_name,
            "total_episodes": len(self.episodes),
            "final_avg_reward": float(np.mean(rewards[-last_n:])),
            "final_max_reward": float(np.max(rewards[-last_n:])),
            "best_reward": float(np.max(rewards)),
            "convergence_episode": self._find_convergence_episode(),
        }

    def _find_convergence_episode(self, threshold: float = 195.0) -> int:
        """
        找到首次收敛的 episode（连续 20 个 episode 平均奖励 >= threshold）。
        threshold=195 是 CartPole 官方认定的"解决"标准。
        """
        window = 20
        rewards = np.array(self.rewards)
        for i in range(window, len(rewards)):
            if np.mean(rewards[i - window:i]) >= threshold:
                return self.episodes[i - window]
        return -1  # 未收敛

    def save_csv(self, filepath: str):
        """将日志保存为 CSV 文件。"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "reward", "steps", "loss", "avg_q", "epsilon"])
            for i in range(len(self.episodes)):
                writer.writerow([
                    self.episodes[i],
                    self.rewards[i],
                    self.steps[i],
                    self.losses[i],
                    self.avg_q_values[i],
                    self.epsilons[i],
                ])
        print(f"  日志已保存: {filepath}")

    def save_summary(self, filepath: str):
        """将摘要保存为 JSON 文件。"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.get_summary(), f, indent=2, ensure_ascii=False)


# ============================================================
# 绘图函数
# ============================================================

# 统一绘图风格
PLOT_STYLE = {
    "figure.facecolor":  "white",
    "axes.facecolor":    "#f8f9fa",
    "axes.grid":         True,
    "grid.alpha":        0.5,
    "grid.linestyle":    "--",
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "legend.fontsize":   10,
}

# 算法对应颜色（保证多图颜色一致）
AGENT_COLORS = {
    "PID":     "#e74c3c",   # 红
    "LQR":     "#e67e22",   # 橙
    "DQN":     "#3498db",   # 蓝
    "PER_DQN": "#2ecc71",   # 绿
}

def _get_color(name: str) -> str:
    for key, color in AGENT_COLORS.items():
        if key in name.upper():
            return color
    return "#9b59b6"  # 默认紫色


def plot_training_curve(
    loggers: Dict[str, "TrainingLogger"],
    save_path: str,
    title: str = "训练奖励曲线",
    smooth_window: int = 50
):
    """
    绘制多个算法的训练奖励曲线（带移动平均平滑）。

    参数：
        loggers    : {算法名: TrainingLogger} 字典
        save_path  : 图片保存路径（.png）
        title      : 图表标题
        smooth_window : 移动平均窗口大小
    """
    plt.rcParams.update(PLOT_STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    ax1, ax2 = axes

    for name, logger in loggers.items():
        episodes = np.array(logger.episodes)
        rewards = np.array(logger.rewards)
        color = _get_color(name)

        # 左图：原始奖励（半透明）+ 移动平均
        ax1.plot(episodes, rewards, alpha=0.15, color=color, linewidth=0.7)
        if len(rewards) >= smooth_window:
            smooth = logger.get_moving_average(rewards, smooth_window)
            x_smooth = episodes[smooth_window - 1:]
            ax1.plot(x_smooth, smooth, label=name, color=color, linewidth=2)
        else:
            ax1.plot(episodes, rewards, label=name, color=color, linewidth=2)

        # 右图：损失曲线（仅 RL 算法有损失）
        if any(l > 0 for l in logger.losses):
            losses = np.array(logger.losses)
            if len(losses) >= smooth_window:
                smooth_loss = logger.get_moving_average(losses, smooth_window)
                x_s = episodes[smooth_window - 1:]
                ax2.plot(x_s, smooth_loss, label=name, color=color, linewidth=2)

    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode 奖励（存活步数）")
    ax1.set_title(f"训练奖励曲线（{smooth_window} 步移动平均）")
    ax1.axhline(y=195, color="black", linestyle=":", linewidth=1.5, label="收敛阈值(195)")
    ax1.legend(loc="upper left")
    ax1.set_ylim(bottom=0)

    ax2.set_xlabel("Episode")
    ax2.set_ylabel("TD Loss")
    ax2.set_title("训练损失曲线")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  训练曲线已保存: {save_path}")


def plot_comparison_bar(
    results: Dict[str, Dict],
    save_path: str,
    title: str = "算法性能对比"
):
    """
    绘制算法性能对比柱状图。

    参数：
        results   : {算法名: {"final_avg_reward": ..., "convergence_episode": ...}} 字典
        save_path : 图片保存路径
        title     : 图表标题
    """
    plt.rcParams.update(PLOT_STYLE)
    agents = list(results.keys())
    metrics = ["final_avg_reward", "convergence_episode"]
    metric_labels = ["最终平均奖励（后100轮）", "首次收敛 Episode"]
    colors = [_get_color(a) for a in agents]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for ax, metric, label in zip(axes, metrics, metric_labels):
        values = []
        valid_agents = []
        for a in agents:
            v = results[a].get(metric, -1)
            if metric == "convergence_episode" and v == -1:
                v = results[a].get("total_episodes", 500)  # 未收敛则用总步数
            values.append(v)
            valid_agents.append(a)

        bars = ax.bar(valid_agents, values,
                      color=[_get_color(a) for a in valid_agents],
                      edgecolor="white", linewidth=1.2, width=0.6)

        # 在柱顶显示数值
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f"{val:.1f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold"
            )

        ax.set_ylabel(label)
        ax.set_title(label)
        ax.set_ylim(0, max(values) * 1.2 if values else 1)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  对比柱状图已保存: {save_path}")


def plot_sensitivity_heatmap(
    param_values: List,
    metric_values: List[float],
    param_name: str,
    metric_name: str,
    save_path: str
):
    """
    绘制单参数敏感性折线图。

    参数：
        param_values  : 参数取值列表
        metric_values : 对应的性能指标列表
        param_name    : 参数名称（x 轴标签）
        metric_name   : 指标名称（y 轴标签）
        save_path     : 保存路径
    """
    plt.rcParams.update(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(7, 4))

    x = list(range(len(param_values)))
    ax.plot(x, metric_values, marker="o", color="#2ecc71",
            linewidth=2, markersize=8, markerfacecolor="white",
            markeredgewidth=2)

    # 标记最优点
    best_idx = int(np.argmax(metric_values))
    ax.scatter([x[best_idx]], [metric_values[best_idx]],
               color="#e74c3c", s=120, zorder=5, label=f"最优: {param_values[best_idx]}")

    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in param_values])
    ax.set_xlabel(param_name)
    ax.set_ylabel(metric_name)
    ax.set_title(f"{param_name} 参数敏感性分析")
    ax.legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  参数敏感性图已保存: {save_path}")


def plot_ablation_radar(
    ablation_results: Dict[str, float],
    save_path: str,
    title: str = "消融实验对比"
):
    """
    绘制消融实验柱状图（各模块去除后的性能变化）。

    参数：
        ablation_results : {变体名: 最终平均奖励} 字典
        save_path        : 保存路径
    """
    plt.rcParams.update(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(9, 5))

    names = list(ablation_results.keys())
    values = list(ablation_results.values())
    full_value = values[0]  # 第一个是完整版

    colors = []
    for i, v in enumerate(values):
        if i == 0:
            colors.append("#2ecc71")   # 完整版：绿色
        elif v < full_value * 0.9:
            colors.append("#e74c3c")   # 性能下降明显：红色
        else:
            colors.append("#3498db")   # 性能接近：蓝色

    bars = ax.barh(names, values, color=colors, edgecolor="white",
                   linewidth=1.2, height=0.6)

    # 在条末显示数值
    for bar, val in zip(bars, values):
        ax.text(
            val + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}",
            va="center", fontsize=10, fontweight="bold"
        )

    ax.axvline(x=full_value, color="#2ecc71", linestyle="--",
               linewidth=1.5, label=f"完整版基准: {full_value:.1f}")
    ax.set_xlabel("最终平均奖励（后100 Episode）")
    ax.set_title(title)
    ax.legend()
    ax.set_xlim(0, max(values) * 1.25)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  消融实验图已保存: {save_path}")


def plot_state_trajectory(
    states_dict: Dict[str, np.ndarray],
    save_path: str,
    title: str = "状态轨迹对比"
):
    """
    绘制测试回合中各状态变量随时间的变化轨迹。

    参数：
        states_dict : {算法名: states_array} states_array shape=(T, 4)
        save_path   : 保存路径
    """
    plt.rcParams.update(PLOT_STYLE)
    state_names = ["小车位置 x (m)", "小车速度 ẋ (m/s)",
                   "摆杆角度 θ (rad)", "摆杆角速度 θ̇ (rad/s)"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for i, (ax, s_name) in enumerate(zip(axes, state_names)):
        for name, states in states_dict.items():
            if states is not None and len(states) > 0:
                t = np.arange(len(states)) * 0.02  # 时间轴（秒）
                ax.plot(t, states[:, i], label=name,
                        color=_get_color(name), linewidth=1.8)
        ax.set_xlabel("时间 (s)")
        ax.set_ylabel(s_name)
        ax.set_title(s_name)
        ax.legend(loc="upper right", fontsize=8)

        # 添加安全边界线（位置和角度）
        if i == 0:
            ax.axhline(y=2.4,  color="red", linestyle=":", alpha=0.6, label="边界")
            ax.axhline(y=-2.4, color="red", linestyle=":", alpha=0.6)
        if i == 2:
            ax.axhline(y=0.2095,  color="red", linestyle=":", alpha=0.6, label="边界")
            ax.axhline(y=-0.2095, color="red", linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  状态轨迹图已保存: {save_path}")
