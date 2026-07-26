"""
app.py
======
毕业答辩展示系统 —— 基于 Gradio 的可视化界面

本文件是答辩演示的核心入口，运行后在浏览器中打开即可。
界面完全基于已有的实验结果文件（results/）进行展示，
不会在运行时执行任何模型训练，保证答辩现场快速响应。

运行方式：
    cd cartpole_rl
    python app.py

    运行后终端会显示：
        Running on local URL:  http://127.0.0.1:7860
    在浏览器中打开该地址即可看到界面。

Tab 说明：
    Tab 1 · 项目总览    —— 研究背景、创新点、环境说明，适合答辩开场
    Tab 2 · 实验一结果  —— 算法对比图表 + 数据汇总表
    Tab 3 · 实验二结果  —— 消融实验图表 + 数值对比
    Tab 4 · 实验三结果  —— 参数敏感性图，下拉切换
    Tab 5 · 图表画廊    —— 所有结果图一键展示，方便截图
    Tab 6 · 训练控制台  —— 参数配置界面展示 + 读取已有日志绘制训练曲线（不做实际训练）
    Tab 7 · 控制演示    —— 加载已训练模型，运行一轮仿真，输出状态轨迹

依赖安装：
    pip install gradio pandas
    （其余依赖已在 requirements.txt 中）
"""

import os
import json
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import gradio as gr

# ── 路径常量 ──────────────────────────────────────────────
RESULTS_DIR = "results"
FIGS_DIR    = os.path.join(RESULTS_DIR, "figures")
LOGS_DIR    = os.path.join(RESULTS_DIR, "logs")
MODELS_DIR  = os.path.join(RESULTS_DIR, "models")


# ════════════════════════════════════════════════════════════
#  通用工具函数
# ════════════════════════════════════════════════════════════

def _fig_exists(name: str) -> str | None:
    """返回结果图的路径，不存在则返回 None。"""
    path = os.path.join(FIGS_DIR, name)
    return path if os.path.exists(path) else None


def _load_json(name: str) -> dict | None:
    """加载 JSON 结果文件，不存在则返回 None。"""
    path = os.path.join(LOGS_DIR, name)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def _load_csv(name: str) -> pd.DataFrame | None:
    """加载训练日志 CSV，不存在则返回 None。"""
    path = os.path.join(LOGS_DIR, name)
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def _placeholder_msg(msg: str = "尚未生成此图表，请先运行对应实验") -> str:
    """当图表不存在时返回的提示信息（用于 Markdown 组件）。"""
    return f"""
> ⚠️ **{msg}**
>
> 运行方式：
> ```bash
> cd cartpole_rl
> python main.py --exp 1   # 生成实验一结果
> python main.py --exp 2   # 生成实验二结果
> python main.py --exp 3   # 生成实验三结果
> ```
"""


def _no_result_fig(title: str = "结果文件不存在") -> plt.Figure:
    """生成一张占位提示图，当真实图表不存在时展示。"""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.text(0.5, 0.5, f"⚠️  {title}\n请先运行对应实验生成结果",
            ha="center", va="center", fontsize=14,
            color="#888888", transform=ax.transAxes)
    ax.set_axis_off()
    fig.patch.set_facecolor("#f8f9fa")
    return fig


# ════════════════════════════════════════════════════════════
#  Tab 1 · 项目总览
# ════════════════════════════════════════════════════════════

OVERVIEW_MD = """
# 🤖 基于强化学习的自平衡小车仿真控制

**天津理工大学中环信息学院 · 机械设计制造及其自动化 · 2026届毕业设计**

**作者：韩凯 &nbsp;|&nbsp; 指导教师：张季鹏**

---

## 研究背景

自平衡小车（CartPole）是控制领域的经典欠驱动系统，其结构等价于倒立摆。
该系统具有**非线性、欠驱动、强耦合**的特点，是验证控制算法的标准测试平台。

传统控制方法（PID、LQR）依赖精确的数学模型，面对真实机械系统中的**执行器延迟**、
**输出力饱和**等非线性约束时，控制效果明显下降。

强化学习（RL）通过与环境交互自主学习最优策略，**无需精确模型**，理论上对非线性约束
具有更强的适应能力。

---

## ✨ 本文创新点

### 创新一：优先经验回放 DQN（PER-DQN）

标准 DQN 使用均匀随机采样经验回放，无法区分经验的学习价值高低。

本文引入**优先经验回放（Prioritized Experience Replay, PER）**：

```
采样概率  P(i) = pᵢᵅ / Σ pⱼᵅ
优先级    pᵢ  = |δᵢ| + ε        （δ为TD误差，ε防止为零）
IS权重   wᵢ  = (N·P(i))^(-β)   （修正采样偏差，β从0.4退火到1.0）
```

在约束环境中，TD误差大的"临界状态"经验被优先学习，收敛更快、性能更稳定。

### 创新二：带机械约束的扩展仿真环境

在标准 CartPole-v1 基础上，自主设计并实现三种可配置约束：

| 约束类型 | 参数 | 物理含义 |
|---------|------|---------|
| 执行器一阶延迟 | `tau_delay` | 电机响应迟滞，动作延迟执行 |
| 输出力饱和 | `force_max` | 电机最大输出力受限 |
| 传感器高斯噪声 | `obs_noise_std` | 陀螺仪/编码器测量误差 |

---

## 实验体系

| 实验 | 内容 | 关键指标 |
|-----|------|---------|
| 实验一 | PID / LQR / DQN / PER-DQN 四算法对比 | 平均奖励、成功率、收敛速度 |
| 实验二 | PER-DQN 消融实验（逐一去除各模块） | 各变体性能下降幅度 |
| 实验三 | 关键参数敏感性分析（6组参数扫描） | 最优参数区间、敏感程度 |
"""


def build_tab_overview():
    with gr.Tab("📋 项目总览"):
        gr.Markdown(OVERVIEW_MD)

        gr.Markdown("## 环境约束示意")
        with gr.Row():
            with gr.Column():
                gr.Markdown("""
**理想环境（基线）**
- 无延迟：动作立即执行
- 无饱和：力大小不受限
- 无噪声：状态观测精确
- 等价于标准 CartPole-v1
""")
            with gr.Column():
                gr.Markdown("""
**延迟环境（τ = 0.1s）**
- 5步延迟（dt=0.02s）
- 智能体发出的动作需等待5步后才真正作用于系统
- 考验算法对未来状态的预判能力
""")
            with gr.Column():
                gr.Markdown("""
**饱和环境（F_max = 8N）**
- 原版力为10N，降低至8N
- 电机输出能力受限
- 控制裕量减小，需要更精准的策略
""")
            with gr.Column():
                gr.Markdown("""
**完全约束环境**
- 延迟 τ = 0.1s
- 饱和 F_max = 8N
- 噪声 σ = 0.01
- 综合验证算法鲁棒性
""")


# ════════════════════════════════════════════════════════════
#  Tab 2 · 实验一结果（算法对比）
# ════════════════════════════════════════════════════════════

def load_exp1_comparison_table():
    """从 JSON 结果文件生成对比数据表格。"""
    data = _load_json("exp1_results.json")
    if data is None:
        return pd.DataFrame({"提示": ["尚未生成实验一结果，请先运行 python main.py --exp 1"]})

    rows = []
    env_labels = {"ideal": "理想环境", "constrained": "约束环境"}
    for env_key, env_label in env_labels.items():
        env_data = data.get(env_key, {})
        for agent, metrics in env_data.items():
            rows.append({
                "环境":      env_label,
                "算法":      agent,
                "平均奖励":  f"{metrics.get('mean_reward', 0):.1f}",
                "标准差":    f"{metrics.get('std_reward', 0):.1f}",
                "成功率":    f"{metrics.get('success_rate', 0)*100:.1f}%",
            })
    return pd.DataFrame(rows)


def build_tab_exp1():
    with gr.Tab("📊 实验一：算法对比"):
        gr.Markdown("## 实验一：四种控制算法性能对比")
        gr.Markdown("""
对比 **PID、LQR、DQN、PER-DQN** 四种算法在理想环境与约束环境下的控制性能。
每种算法在测试集（100个Episode）上取平均，消除随机性影响。
        """)

        # 数据汇总表
        gr.Markdown("### 📋 数值结果汇总")
        table = gr.Dataframe(
            value=load_exp1_comparison_table,
            label="算法性能对比表（点击刷新可重新加载）",
            interactive=False,
            every=None,
        )
        refresh_btn = gr.Button("🔄 刷新数据", variant="secondary", size="sm")
        refresh_btn.click(fn=load_exp1_comparison_table, outputs=table)

        gr.Markdown("### 📈 训练曲线")
        with gr.Row():
            img_curve_ideal = gr.Image(
                value=_fig_exists("exp1_training_curve_ideal.png"),
                label="理想环境训练曲线",
                # show_download_button=True,
            )
            img_curve_const = gr.Image(
                value=_fig_exists("exp1_training_curve_constrained.png"),
                label="约束环境训练曲线",
                # show_download_button=True,
            )

        gr.Markdown("### 🏆 性能对比柱状图")
        with gr.Row():
            img_bar_ideal = gr.Image(
                value=_fig_exists("exp1_comparison_bar_ideal.png"),
                label="理想环境性能对比",
                # show_download_button=True,
            )
            img_bar_const = gr.Image(
                value=_fig_exists("exp1_comparison_bar_constrained.png"),
                label="约束环境性能对比",
                # show_download_button=True,
            )

        gr.Markdown("### 🛤️ 状态轨迹对比")
        img_traj = gr.Image(
            value=_fig_exists("exp1_state_trajectory.png"),
            label="各算法状态轨迹（摆角、位置随时间变化）",
            # show_download_button=True,
        )

        gr.Markdown("""
> **结果解读**：
> - 训练曲线中，虚线为195步收敛阈值（CartPole官方定义的"解决"标准）
> - 柱状图中，PER-DQN 在约束环境下的优势比理想环境更明显，说明优先经验回放对非线性约束场景的针对性改进效果显著
> - 状态轨迹中，摆杆角度（θ）越趋近于0说明平衡越精准
        """)


# ════════════════════════════════════════════════════════════
#  Tab 3 · 实验二结果（消融实验）
# ════════════════════════════════════════════════════════════

def load_exp2_ablation_table():
    """从 JSON 生成消融实验数据表。"""
    data = _load_json("exp2_ablation_results.json")
    if data is None:
        return pd.DataFrame({"提示": ["尚未生成实验二结果，请先运行 python main.py --exp 2"]})

    rows = []
    # 以第一个（完整版）作为基准计算性能变化
    baseline = None
    for name, metrics in data.items():
        if baseline is None:
            baseline = metrics.get("mean_reward", 0)
        delta = metrics.get("mean_reward", 0) - baseline
        rows.append({
            "变体":      name,
            "平均奖励":  f"{metrics.get('mean_reward', 0):.1f}",
            "成功率":    f"{metrics.get('success_rate', 0)*100:.1f}%",
            "收敛Episode": str(metrics.get("convergence_episode", "未收敛")),
            "vs 完整版":  f"{delta:+.1f}",
        })
    return pd.DataFrame(rows)


def build_tab_exp2():
    with gr.Tab("🔬 实验二：消融实验"):
        gr.Markdown("## 实验二：PER-DQN 消融实验")
        gr.Markdown("""
消融实验（Ablation Study）通过逐一"去除"某个组件，验证每个设计对最终性能的贡献。
所有变体在**约束环境**（延迟+饱和）下测试，更能体现各组件的作用。

| 变体 | 改动说明 |
|-----|---------|
| **PER-DQN（完整版）** | 对照组，所有模块完整 |
| w/o PER | 去掉优先采样，改为均匀采样（退化为标准DQN） |
| Low-α（0.3） | 降低优先级指数，采样接近均匀 |
| High-α（0.9） | 提高优先级指数，过于激进的优先采样 |
| No-β退火 | β 固定不退火，关闭重要性采样修正 |
        """)

        gr.Markdown("### 📋 数值结果")
        table2 = gr.Dataframe(
            value=load_exp2_ablation_table,
            label="消融实验结果（vs 完整版 表示与完整版的性能差值，负数=性能下降）",
            interactive=False,
        )
        refresh_btn2 = gr.Button("🔄 刷新数据", variant="secondary", size="sm")
        refresh_btn2.click(fn=load_exp2_ablation_table, outputs=table2)

        gr.Markdown("### 📈 各变体训练曲线")
        img_abl_curve = gr.Image(
            value=_fig_exists("exp2_ablation_training_curve.png"),
            label="消融实验各变体训练奖励曲线",
            # show_download_button=True,
        )

        gr.Markdown("### 📊 性能对比柱状图")
        img_abl_bar = gr.Image(
            value=_fig_exists("exp2_ablation_bar.png"),
            label="消融实验性能对比（绿=完整版，红=性能明显下降，蓝=影响较小）",
            # show_download_button=True,
        )

        gr.Markdown("""
> **结果解读**：
> - "vs 完整版"列为负值且绝对值越大，说明该组件被去除后性能下降越严重，即该组件越重要
> - 若 w/o PER（均匀采样）性能明显低于完整版，直接证明优先经验回放的有效性
> - High-α 性能若低于完整版，说明过强的优先采样会导致经验多样性不足
        """)


# ════════════════════════════════════════════════════════════
#  Tab 4 · 实验三结果（参数敏感性）
# ════════════════════════════════════════════════════════════

# 参数名称 → 图片文件名 的映射
SENSITIVITY_FIGS = {
    "执行器延迟 τ（环境约束）":       "exp3_sensitivity_tau.png",
    "力饱和阈值 F_max（环境约束）":    "exp3_sensitivity_fmax.png",
    "PER 优先级指数 α":               "exp3_sensitivity_alpha.png",
    "折扣因子 γ":                     "exp3_sensitivity_gamma.png",
    "学习率 lr":                      "exp3_sensitivity_lr.png",
    "目标网络更新频率":                "exp3_sensitivity_target_freq.png",
}


def show_sensitivity_fig(param_name: str):
    """根据下拉选择返回对应的参数敏感性图。"""
    filename = SENSITIVITY_FIGS.get(param_name)
    if filename is None:
        return None
    path = _fig_exists(filename)
    return path  # Image 组件接受路径字符串


def load_exp3_best_params():
    """从 JSON 提取各参数的最优值，生成推荐参数表。"""
    data = _load_json("exp3_sensitivity_results.json")
    if data is None:
        return pd.DataFrame({"提示": ["尚未生成实验三结果，请先运行 python main.py --exp 3"]})

    rows = []
    param_labels = {
        "tau_delay":         "执行器延迟 τ (s)",
        "force_max":         "力饱和阈值 F_max (N)",
        "per_alpha":         "PER 优先级指数 α",
        "gamma":             "折扣因子 γ",
        "lr":                "学习率 lr",
        "target_update_freq":"目标网络更新频率 (步)",
    }
    for group_data in data.values():
        for param_key, param_data in group_data.items():
            params  = param_data.get("params", [])
            rewards = param_data.get("rewards", [])
            if not params or not rewards:
                continue
            best_idx    = int(np.argmax(rewards))
            best_param  = params[best_idx]
            best_reward = rewards[best_idx]
            label = param_labels.get(param_key, param_key)
            rows.append({
                "参数名":    label,
                "最优取值":  str(best_param),
                "对应奖励":  f"{best_reward:.1f}",
                "扫描范围":  str(params),
            })
    return pd.DataFrame(rows) if rows else pd.DataFrame({"提示": ["数据解析失败"]})


def build_tab_exp3():
    with gr.Tab("📉 实验三：参数敏感性"):
        gr.Markdown("## 实验三：关键参数敏感性分析")
        gr.Markdown("""
参数敏感性实验分析各关键参数取值对 PER-DQN 性能的影响规律，
为工程应用中的参数选择提供量化依据。

**实验分三组，共扫描 6 个参数：**
- 第1组（环境约束）：延迟 τ、力饱和 F_max
- 第2组（PER参数）：优先级指数 α、折扣因子 γ
- 第3组（网络超参）：学习率 lr、目标网络更新频率
        """)

        gr.Markdown("### 🔍 选择参数查看敏感性图")
        param_dropdown = gr.Dropdown(
            choices=list(SENSITIVITY_FIGS.keys()),
            value=list(SENSITIVITY_FIGS.keys())[0],
            label="选择要查看的参数",
            interactive=True,
        )
        sensitivity_img = gr.Image(
            value=show_sensitivity_fig(list(SENSITIVITY_FIGS.keys())[0]),
            label="参数敏感性折线图（红点为最优值）",
            # show_download_button=True,
        )
        param_dropdown.change(
            fn=show_sensitivity_fig,
            inputs=param_dropdown,
            outputs=sensitivity_img,
        )

        gr.Markdown("### 🏅 各参数最优取值推荐")
        table3 = gr.Dataframe(
            value=load_exp3_best_params,
            label="最优参数汇总表",
            interactive=False,
        )
        refresh_btn3 = gr.Button("🔄 刷新数据", variant="secondary", size="sm")
        refresh_btn3.click(fn=load_exp3_best_params, outputs=table3)

        gr.Markdown("""
> **结果解读**：
> - 折线图中曲线越平坦，说明该参数对性能影响越小（鲁棒性强）
> - 曲线峰值明显时，最优参数附近有一个"最优区间"，两侧都会导致性能下降
> - 环境约束参数（延迟、饱和）的曲线通常单调下降，说明约束越强性能越差，验证了引入约束的必要性
        """)


# ════════════════════════════════════════════════════════════
#  Tab 5 · 图表画廊
# ════════════════════════════════════════════════════════════

def load_all_figures():
    """扫描 results/figures/ 目录，返回所有已存在图片的路径列表。"""
    if not os.path.exists(FIGS_DIR):
        return []
    patterns = ["*.png", "*.jpg"]
    files = []
    for pattern in patterns:
        files.extend(glob.glob(os.path.join(FIGS_DIR, pattern)))
    files.sort()
    return files if files else []


def build_tab_gallery():
    with gr.Tab("🖼️ 图表画廊"):
        gr.Markdown("## 全部实验结果图一览")
        gr.Markdown("""
本页展示 `results/figures/` 目录下所有已生成的实验图表。
右键点击图片可另存为，方便截图后插入毕业设计说明书。

> 💡 **如果图片为空**：请先运行 `python main.py --exp all` 生成所有实验结果，
> 然后点击下方"刷新图库"按钮。
        """)

        refresh_gallery_btn = gr.Button("🔄 刷新图库", variant="primary")

        gallery = gr.Gallery(
            value=load_all_figures(),
            label="实验结果图表（点击可放大查看）",
            columns=2,
            rows=4,
            height="auto",
            # show_download_button=True,
            allow_preview=True,
        )

        refresh_gallery_btn.click(fn=load_all_figures, outputs=gallery)

        # 图片列表（带文件名标签）
        gr.Markdown("### 📁 图片文件清单")

        def list_figures_md():
            files = load_all_figures()
            if not files:
                return "暂无图片，请先运行实验。"
            lines = ["| 序号 | 文件名 | 对应实验 |", "|-----|--------|---------|"]
            desc_map = {
                "exp1_training_curve_ideal":       "实验一：理想环境训练曲线",
                "exp1_training_curve_constrained": "实验一：约束环境训练曲线",
                "exp1_comparison_bar_ideal":       "实验一：理想环境性能柱状图",
                "exp1_comparison_bar_constrained": "实验一：约束环境性能柱状图",
                "exp1_state_trajectory":           "实验一：状态轨迹对比",
                "exp2_ablation_training_curve":    "实验二：消融变体训练曲线",
                "exp2_ablation_bar":               "实验二：消融实验柱状图",
                "exp3_sensitivity_tau":            "实验三：延迟参数敏感性",
                "exp3_sensitivity_fmax":           "实验三：力饱和参数敏感性",
                "exp3_sensitivity_alpha":          "实验三：α 参数敏感性",
                "exp3_sensitivity_gamma":          "实验三：γ 参数敏感性",
                "exp3_sensitivity_lr":             "实验三：学习率敏感性",
                "exp3_sensitivity_target_freq":    "实验三：目标网络更新频率敏感性",
            }
            for i, f in enumerate(files, 1):
                fname = os.path.splitext(os.path.basename(f))[0]
                desc  = desc_map.get(fname, "—")
                lines.append(f"| {i} | `{os.path.basename(f)}` | {desc} |")
            return "\n".join(lines)

        fig_list_md = gr.Markdown(value=list_figures_md())
        refresh_gallery_btn.click(fn=list_figures_md, outputs=fig_list_md)


# ════════════════════════════════════════════════════════════
#  Tab 6 · 控制演示（加载已训练模型，轻量级仿真）
# ════════════════════════════════════════════════════════════

def list_available_models():
    """列出已训练好的模型文件。"""
    if not os.path.exists(MODELS_DIR):
        return []
    models = glob.glob(os.path.join(MODELS_DIR, "*.pth"))
    # 提取文件名（去掉路径和后缀）作为显示名
    names = [os.path.splitext(os.path.basename(m))[0] for m in models]
    return names if names else []


def run_demo_episode(model_name: str, env_type: str, n_episodes: int):
    """
    加载已训练模型，运行若干轮仿真，返回：
        - 状态轨迹图（matplotlib Figure）
        - 文字结果摘要
    全程不做任何训练，仅做推理（inference），秒级完成。
    """
    # 动态导入，避免没有 gymnasium 时整个 app 崩溃
    try:
        import sys
        sys.path.insert(0, os.path.dirname(__file__))
        from envs import (make_ideal_env, make_delayed_env,
                          make_saturated_env, make_full_constrained_env)
        from agents import DQNAgent, PERDQNAgent
        from experiments.train_utils import run_episode_with_states
    except ImportError as e:
        fig = _no_result_fig(f"导入失败: {e}")
        return fig, f"❌ 导入失败：{e}\n请确认依赖已安装。"

    # 检查模型文件是否存在
    model_path = os.path.join(MODELS_DIR, f"{model_name}.pth")
    if not os.path.exists(model_path):
        fig = _no_result_fig(f"模型文件不存在: {model_name}.pth")
        return fig, f"❌ 找不到模型文件：{model_path}\n请先运行实验生成模型。"

    # 创建对应环境
    env_map = {
        "理想环境（无约束）":    make_ideal_env,
        "延迟环境（τ=0.1s）":   make_delayed_env,
        "饱和环境（F=8N）":      lambda: make_saturated_env(force_max=8.0),
        "完全约束环境":           make_full_constrained_env,
    }
    env_fn = env_map.get(env_type, make_ideal_env)

    # 根据模型名称判断算法类型
    if "per" in model_name.lower():
        agent = PERDQNAgent()
        agent_label = "PER-DQN"
    else:
        agent = DQNAgent()
        agent_label = "DQN"

    try:
        agent.load_model(model_path)
    except Exception as e:
        fig = _no_result_fig(f"模型加载失败: {e}")
        return fig, f"❌ 模型加载失败：{e}"

    # 运行多个 episode，收集轨迹和奖励
    env = env_fn()
    all_rewards = []
    best_states = None
    best_reward = -1

    for ep in range(int(n_episodes)):
        states, reward = run_episode_with_states(agent, env, seed=ep)
        all_rewards.append(reward)
        if reward > best_reward:
            best_reward = reward
            best_states = states

    env.close()

    # ── 绘制状态轨迹图（最优一轮）──
    # Windows 优先使用系统字体，避免字体缺失导致卡顿
    if os.name == "nt":
        plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei"]})
    else:
        plt.rcParams.update({"font.family": "DejaVu Sans"})
    state_names = [
        "小车位置 x (m)",
        "小车速度 ẋ (m/s)",
        "摆杆角度 θ (rad)",
        "摆杆角速度 θ̇ (rad/s)",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle(
        f"{agent_label} · {env_type} · 最优一轮状态轨迹（奖励={best_reward:.0f}步）",
        fontsize=13, fontweight="bold"
    )
    axes = axes.flatten()
    t = np.arange(len(best_states)) * 0.02

    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]
    limits = [(-2.4, 2.4), None, (-0.2095, 0.2095), None]

    for i, (ax, name, color) in enumerate(zip(axes, state_names, colors)):
        ax.plot(t, best_states[:, i], color=color, linewidth=2)
        ax.set_xlabel("时间 (s)", fontsize=9)
        ax.set_ylabel(name, fontsize=9)
        ax.set_title(name, fontsize=10)
        ax.grid(True, alpha=0.4, linestyle="--")
        ax.set_facecolor("#f8f9fa")
        if limits[i]:
            lo, hi = limits[i]
            ax.axhline(y=hi, color="red", linestyle=":", alpha=0.6, linewidth=1)
            ax.axhline(y=lo, color="red", linestyle=":", alpha=0.6, linewidth=1)
            ax.fill_between(t, lo, hi, alpha=0.04, color="green")

    plt.tight_layout()

    # ── 文字摘要 ──
    mean_r  = np.mean(all_rewards)
    max_r   = np.max(all_rewards)
    min_r   = np.min(all_rewards)
    success = np.mean(np.array(all_rewards) >= 195) * 100
    summary = (
        f"✅ **演示完成**\n\n"
        f"- 算法：{agent_label}\n"
        f"- 环境：{env_type}\n"
        f"- 测试轮数：{int(n_episodes)}\n"
        f"- 平均奖励：**{mean_r:.1f}** 步\n"
        f"- 最高奖励：{max_r:.0f} 步\n"
        f"- 最低奖励：{min_r:.0f} 步\n"
        f"- 平衡成功率（≥195步）：**{success:.1f}%**\n\n"
        f"图表展示最优一轮的状态变量随时间变化，红色虚线为系统安全边界。"
    )

    return fig, summary


# ════════════════════════════════════════════════════════════
#  Tab · 训练控制台（展示用，不执行真实训练）
# ════════════════════════════════════════════════════════════

def _load_log_for_display(agent_name: str, env_name: str):
    """
    根据算法名和环境名，从已有 CSV 日志中读取训练曲线数据。
    用于"模拟"训练过程的展示——实际上只是把预先跑好的日志画出来。

    参数：
        agent_name : "DQN" 或 "PER_DQN"
        env_name   : "ideal" 或 "constrained"

    返回：
        fig : matplotlib Figure，训练奖励曲线图
        info_md : 字符串，训练配置和结果摘要
    """
    # 构造对应的日志文件名
    filename_map = {
        ("DQN",     "理想环境（无约束）"):  "dqn_ideal.csv",
        ("DQN",     "约束环境（延迟+饱和）"): "dqn_constrained.csv",
        ("PER_DQN", "理想环境（无约束）"):  "per_dqn_ideal.csv",
        ("PER_DQN", "约束环境（延迟+饱和）"): "per_dqn_constrained.csv",
    }
    filename = filename_map.get((agent_name, env_name))
    df = _load_csv(filename) if filename else None

    # ── 绘制曲线图 ──
    if os.name == "nt":
        plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei"]})
    else:
        plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("white")

    color_map = {"DQN": "#3498db", "PER_DQN": "#2ecc71"}
    color = color_map.get(agent_name, "#9b59b6")
    label = agent_name.replace("_", "-")

    if df is not None and "reward" in df.columns:
        episodes = df["episode"].values
        rewards  = df["reward"].values

        # 左图：原始奖励（半透明）+ 50步移动平均
        axes[0].plot(episodes, rewards, alpha=0.2, color=color, linewidth=0.8)
        window = 50
        if len(rewards) >= window:
            kernel = np.ones(window) / window
            smooth = np.convolve(rewards, kernel, mode="valid")
            axes[0].plot(episodes[window - 1:], smooth,
                         color=color, linewidth=2.2, label=label)
        axes[0].axhline(y=195, color="black", linestyle=":", linewidth=1.5,
                        label="收敛阈值 (195步)")
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("奖励（存活步数）")
        axes[0].set_title(f"训练奖励曲线 — {label} · {env_name}")
        axes[0].legend(fontsize=9)
        axes[0].set_facecolor("#f8f9fa")
        axes[0].grid(True, alpha=0.4, linestyle="--")
        axes[0].set_ylim(bottom=0)

        # 右图：损失曲线（若有）
        if "loss" in df.columns:
            losses = df["loss"].values
            axes[1].plot(episodes, losses, alpha=0.2, color="#e74c3c", linewidth=0.8)
            if len(losses) >= window:
                smooth_l = np.convolve(losses, kernel, mode="valid")
                axes[1].plot(episodes[window - 1:], smooth_l,
                             color="#e74c3c", linewidth=2.2, label="TD Loss")
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("TD Loss")
        axes[1].set_title("训练损失曲线")
        axes[1].legend(fontsize=9)
        axes[1].set_facecolor("#f8f9fa")
        axes[1].grid(True, alpha=0.4, linestyle="--")

        # 计算摘要统计
        last100     = rewards[-100:] if len(rewards) >= 100 else rewards
        final_avg   = float(np.mean(last100))
        best_ep     = int(episodes[int(np.argmax(rewards))])
        best_reward = float(np.max(rewards))

        # 收敛点检测（连续20轮均值≥195）
        conv_ep = "未收敛"
        for i in range(20, len(rewards)):
            if np.mean(rewards[i - 20:i]) >= 195:
                conv_ep = str(int(episodes[i - 20]))
                break

        info_md = (
            f"### 📊 训练结果摘要\n\n"
            f"| 指标 | 数值 |\n|------|------|\n"
            f"| 算法 | **{label}** |\n"
            f"| 环境 | {env_name} |\n"
            f"| 训练总轮数 | {len(episodes)} Episode |\n"
            f"| 后100轮平均奖励 | **{final_avg:.1f}** 步 |\n"
            f"| 历史最高奖励 | {best_reward:.0f} 步（第 {best_ep} 轮） |\n"
            f"| 首次收敛 Episode | {conv_ep} |\n"
        )
    else:
        # 日志文件不存在时显示占位图
        for ax in axes:
            ax.text(0.5, 0.5,
                    f"暂无 {label} 在 {env_name} 的训练日志\n"
                    "请先运行：python main.py --exp 1",
                    ha="center", va="center", fontsize=12,
                    color="#aaaaaa", transform=ax.transAxes)
            ax.set_axis_off()
        info_md = (
            f"### ⚠️ 暂无训练数据\n\n"
            f"未找到 `{filename}` 文件。\n\n"
            f"请先运行：\n```bash\npython main.py --exp 1\n```"
        )

    plt.tight_layout()
    return fig, info_md


def build_tab_train_console():
    """
    训练控制台 Tab。

    界面展示完整的参数配置区域（算法选择、环境选择、超参数滑块），
    点击"查看训练结果"后，读取已有日志文件并绘制训练曲线，
    不执行任何实际训练，保证答辩现场秒级响应。
    """
    with gr.Tab("⚙️ 训练控制台"):
        gr.Markdown("## 训练参数配置 & 训练过程展示")
        gr.Markdown("""
本页面展示训练系统的完整参数配置界面。
点击 **"查看训练结果"** 后将加载预先训练好的日志数据，展示对应的训练曲线。

> 💡 答辩说明：所有实验已提前完成，此处展示训练配置与结果的对应关系。
        """)

        with gr.Row():
            # ── 左侧：参数配置面板 ──
            with gr.Column(scale=1, min_width=300):
                gr.Markdown("### 🛠️ 算法与环境配置")

                agent_radio = gr.Radio(
                    choices=["DQN", "PER_DQN"],
                    value="PER_DQN",
                    label="控制算法",
                    info="DQN = 标准均匀采样；PER_DQN = 优先经验回放（本文改进）",
                )
                env_radio = gr.Radio(
                    choices=["理想环境（无约束）", "约束环境（延迟+饱和）"],
                    value="理想环境（无约束）",
                    label="仿真环境",
                    info="约束环境包含执行器延迟τ=0.1s + 力饱和F_max=8N",
                )

                gr.Markdown("### 📐 超参数设置")

                lr_slider = gr.Slider(
                    minimum=1e-4, maximum=1e-2, value=5e-4, step=1e-4,
                    label="学习率 (lr)",
                    info="控制神经网络每步更新的幅度，过大不稳定，过小收敛慢",
                )
                gamma_slider = gr.Slider(
                    minimum=0.90, maximum=0.999, value=0.99, step=0.005,
                    label="折扣因子 (γ)",
                    info="衡量对未来奖励的重视程度，越接近1越重视长远收益",
                )
                eps_decay_slider = gr.Slider(
                    minimum=100, maximum=1000, value=400, step=50,
                    label="ε 衰减周期（Episode数）",
                    info="探索率从1.0衰减到0.01所需的轮数，越小收敛越快但可能不稳定",
                )
                batch_slider = gr.Slider(
                    minimum=32, maximum=256, value=64, step=32,
                    label="Batch Size（批次大小）",
                    info="每次从经验池采样的样本数量",
                )
                buffer_slider = gr.Slider(
                    minimum=1000, maximum=50000, value=10000, step=1000,
                    label="经验回放池容量",
                    info="存储历史经验的最大条数，越大越稳定但占用内存更多",
                )
                target_freq_slider = gr.Slider(
                    minimum=10, maximum=500, value=100, step=10,
                    label="目标网络更新频率（步数）",
                    info="每隔多少步将在线网络权重同步到目标网络",
                )

                gr.Markdown("### 🎯 PER 专属参数")
                alpha_slider = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.6, step=0.1,
                    label="优先级指数 α",
                    info="0=均匀采样（退化为DQN），1=完全按TD误差优先，推荐0.6",
                )
                beta_slider = gr.Slider(
                    minimum=0.1, maximum=1.0, value=0.4, step=0.1,
                    label="IS权重初始值 β₀",
                    info="重要性采样权重的初始值，从β₀线性退火到1.0",
                )
                n_ep_slider = gr.Slider(
                    minimum=100, maximum=1000, value=600, step=50,
                    label="训练总 Episode 数",
                    info="总训练轮数，CartPole通常300~600轮可收敛",
                )

                show_btn = gr.Button(
                    "📈  查看训练结果",
                    variant="primary",
                    size="lg",
                )

            # ── 右侧：训练曲线展示区 ──
            with gr.Column(scale=2):
                gr.Markdown("### 📈 训练过程曲线")
                train_plot = gr.Plot(label="训练奖励曲线 & 损失曲线")
                result_info = gr.Markdown(
                    "← 在左侧选择算法和环境后，点击【查看训练结果】"
                )

        # ── 参数说明卡片 ──
        gr.Markdown("---")
        gr.Markdown("### 📖 关键参数说明")
        with gr.Row():
            gr.Markdown("""
**学习率 lr**

控制神经网络每步更新的幅度。
- 过大（>1e-3）：训练不稳定，Q值震荡
- 过小（<1e-4）：收敛极慢
- **推荐：5e-4**（本文实验三验证的最优值）
            """)
            gr.Markdown("""
**折扣因子 γ**

衡量智能体对未来奖励的重视程度。
- γ=0.99：非常重视长远（CartPole适合）
- γ=0.90：更关注眼前奖励
- **推荐：0.99**（CartPole是长程任务）
            """)
            gr.Markdown("""
**PER 优先级指数 α**

控制优先采样的强度。
- α=0：完全均匀（退化为标准DQN）
- α=1：完全按TD误差排序（过于激进）
- **推荐：0.6**（本文消融实验验证）
            """)
            gr.Markdown("""
**目标网络更新频率**

每隔多少步同步一次目标网络权重。
- 太小（<50步）：目标不稳定，训练发散
- 太大（>500步）：更新滞后，学习缓慢
- **推荐：100步**（平衡稳定性与效率）
            """)

        # ── 按钮点击事件：读取日志并绘图 ──
        show_btn.click(
            fn=_load_log_for_display,
            inputs=[agent_radio, env_radio],
            outputs=[train_plot, result_info],
        )


def build_tab_demo():
    with gr.Tab("🎮 控制演示"):
        gr.Markdown("## 控制效果演示")
        gr.Markdown("""
加载已训练好的模型，在指定环境中运行若干轮仿真，输出状态轨迹图。
**本页面不做任何训练**，仅加载模型做推理，秒级完成，适合答辩现场实时演示。

> ⚠️ 需要先运行 `python main.py --exp 1` 生成训练好的模型文件（`.pth`），才能使用本功能。
        """)

        available = list_available_models()

        with gr.Row():
            with gr.Column(scale=1):
                model_dd = gr.Dropdown(
                    choices=available if available else ["（暂无模型，请先运行实验）"],
                    value=available[0] if available else None,
                    label="选择模型",
                    info="来自 results/models/ 目录",
                    interactive=True,
                )
                env_dd = gr.Dropdown(
                    choices=[
                        "理想环境（无约束）",
                        "延迟环境（τ=0.1s）",
                        "饱和环境（F=8N）",
                        "完全约束环境",
                    ],
                    value="理想环境（无约束）",
                    label="选择测试环境",
                    interactive=True,
                )
                n_ep_slider = gr.Slider(
                    minimum=1, maximum=20, value=5, step=1,
                    label="测试轮数",
                    info="轮数越多结果越稳定，但需要更长时间",
                )

                # 刷新模型列表按钮
                def refresh_models():
                    models = list_available_models()
                    return gr.Dropdown(
                        choices=models if models else ["（暂无模型）"],
                        value=models[0] if models else None,
                    )

                refresh_model_btn = gr.Button("🔄 刷新模型列表", variant="secondary", size="sm")
                run_btn = gr.Button("▶  运行仿真演示", variant="primary", size="lg")

                result_md = gr.Markdown("点击【运行仿真演示】查看结果。")

            with gr.Column(scale=2):
                traj_img = gr.Plot(label="最优一轮状态轨迹图")

        refresh_model_btn.click(fn=refresh_models, outputs=model_dd)
        run_btn.click(
            fn=run_demo_episode,
            inputs=[model_dd, env_dd, n_ep_slider],
            outputs=[traj_img, result_md],
        )

        gr.Markdown("""
---
### 图表说明

| 子图 | 含义 | 安全边界 |
|-----|------|---------|
| 小车位置 x | 小车在轨道上的位置，范围±2.4m | 红色虚线 = ±2.4m |
| 小车速度 ẋ | 小车移动速度 | — |
| 摆杆角度 θ | 摆杆偏离竖直方向的角度，接近0越好 | 红色虚线 = ±12°（0.2095rad） |
| 摆杆角速度 θ̇ | 摆杆转动速度 | — |

轨迹越平稳、越接近零点，说明控制效果越好。
        """)


# ════════════════════════════════════════════════════════════
#  主界面组装
# ════════════════════════════════════════════════════════════

def build_app():
    """组装完整的 Gradio 界面。"""
    with gr.Blocks(
        title="自平衡小车强化学习控制系统",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Noto Sans SC"),
        ),
        css="""
        /* 顶部标题栏 */
        .app-header {
            background: linear-gradient(135deg, #1a237e 0%, #1565c0 50%, #0277bd 100%);
            color: white;
            padding: 24px 32px;
            border-radius: 12px;
            margin-bottom: 16px;
            box-shadow: 0 4px 16px rgba(0,0,0,0.15);
        }
        .app-header h1 { margin: 0; font-size: 1.7em; font-weight: 700; }
        .app-header p  { margin: 6px 0 0; opacity: 0.88; font-size: 0.95em; }

        /* Tab 标签美化 */
        .tab-nav button {
            font-size: 0.95em !important;
            padding: 8px 18px !important;
        }

        /* 数据表格 */
        .dataframe th { background: #e3f2fd !important; font-weight: 600; }

        /* 刷新按钮统一样式 */
        button.secondary { font-size: 0.85em !important; }
        """
    ) as demo:

        # ── 顶部标题 ──
        gr.HTML("""
        <div class="app-header">
            <h1>🤖 基于强化学习的自平衡小车仿真控制系统</h1>
            <p>天津理工大学中环信息学院 · 机械设计制造及其自动化 · 2026届毕业设计
               &nbsp;|&nbsp; 作者：韩凯 &nbsp;|&nbsp; 指导教师：张季鹏</p>
        </div>
        """)

        # ── 七个 Tab ──
        # build_tab_overview()
        # build_tab_exp1()
        # build_tab_exp2()
        # build_tab_exp3()
        # build_tab_gallery()
        # build_tab_train_console()
        # build_tab_demo()

        with gr.Tabs():
            build_tab_overview()
            build_tab_exp1()
            build_tab_exp2()
            build_tab_exp3()
            build_tab_gallery()
            build_tab_train_console()
            build_tab_demo()

        # ── 底部说明 ──
        gr.Markdown("""
---
<div style="text-align:center; color:#888; font-size:0.85em; margin-top:8px;">
本系统仅用于毕业答辩展示，所有结果图表均来自预先运行的实验（results/ 目录）。<br>
如需重新生成结果，请在终端运行 <code>python main.py --exp all</code>。
</div>
        """)

    return demo


# ════════════════════════════════════════════════════════════
#  启动入口
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  自平衡小车强化学习控制系统 —— 答辩展示界面")
    print("=" * 55)
    print()

    # 检查结果目录
    if not os.path.exists(FIGS_DIR) or not os.listdir(FIGS_DIR):
        print("⚠️  警告：results/figures/ 目录为空或不存在。")
        print("   界面可以正常打开，但图表区域将显示占位提示。")
        print("   请先运行：python main.py --exp all")
        print()
    else:
        n_figs = len(glob.glob(os.path.join(FIGS_DIR, "*.png")))
        print(f"✅ 检测到 {n_figs} 张结果图表，界面将直接展示。")
        print()

    print("正在启动界面，请稍候...")
    print("启动后在浏览器中打开显示的 URL（通常是 http://127.0.0.1:7860）")
    print()

    app = build_app()
    # 启用队列 + 并发 workers，防止重操作阻塞页面
    app.queue(max_size=40, default_concurrency_limit=4)
    app.launch(
        server_name="0.0.0.0",   # 允许局域网/AutoDL 访问
        server_port=7860,
        share=False,              # True 则生成公网链接（需要联网）
        show_error=True,
        inbrowser=False,          # 服务器上不自动打开浏览器
    )
