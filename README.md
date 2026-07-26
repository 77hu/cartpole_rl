<p align="center">
  <h1 align="center">🤖 cartpole_rl</h1>
  <p align="center"><b>基于强化学习的自平衡小车仿真控制系统</b></p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/Gymnasium-0.29.1-00897B?logo=openai&logoColor=white" alt="Gymnasium">
    <img src="https://img.shields.io/badge/Gradio-4.0+-F97316?logo=gradio&logoColor=white" alt="Gradio">
    <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
  </p>
</p>

---

> 📌 **天津理工大学中环信息学院 · 机械设计制造及其自动化 · 2026 届毕业设计**  
> 👤 作者：韩凯 &nbsp;|&nbsp; 🎓 指导教师：张季鹏

本项目面向毕设答辩场景，构建带机械约束的扩展 CartPole 仿真环境（执行器延迟 + 力饱和 + 传感器噪声），实现优先经验回放 DQN（PER-DQN）改进算法，设计三组系统实验（算法对比 / 消融实验 / 参数敏感性），开发 7 Tab 可视化 Web 界面，验证 RL 方法在非线性约束场景下相对传统控制的优势。

项目覆盖 **环境构建 → 算法实现 → 实验运行 → 结果展示** 的完整管线，所有输出（图表 / 日志 / 模型）自动保存到 `results/` 目录。

---

## 📑 目录

- [1 项目介绍](#1-项目介绍)
  - [1.1 关于自平衡小车控制](#11-关于自平衡小车控制)
  - [1.2 目录结构](#12-目录结构)
  - [1.3 依赖](#13-依赖)
  - [1.4 系统架构](#14-系统架构)
  - [1.5 创新点](#15-创新点)
- [2 如何使用](#2-如何使用)
  - [2.1 环境配置](#21-环境配置)
  - [2.2 快速验证](#22-快速验证)
  - [2.3 运行实验](#23-运行实验)
  - [2.4 启动答辩界面](#24-启动答辩界面)
  - [2.5 界面功能介绍](#25-界面功能介绍)
- [3 实验设计与评价指标](#3-实验设计与评价指标)
  - [3.1 实验一：算法对比](#31-实验一算法对比)
  - [3.2 实验二：消融实验](#32-实验二消融实验)
  - [3.3 实验三：参数敏感性](#33-实验三参数敏感性)
  - [3.4 评价指标](#34-评价指标)
  - [3.5 输出产物](#35-输出产物)
- [4 开发说明](#4-开发说明)
  - [4.1 约束环境实现](#41-约束环境实现)
  - [4.2 PER 采样机制](#42-per-采样机制)
  - [4.3 经典控制器集成](#43-经典控制器集成)
  - [4.4 界面设计](#44-界面设计)


# 1. 项目介绍

## 1.1 关于自平衡小车控制

自平衡小车（CartPole）是控制领域最经典的欠驱动系统，其结构等价于倒立摆，具有 **非线性、欠驱动、强耦合** 的特点。该系统被广泛用作验证控制算法的标准测试平台。

传统控制方法（PID、LQR）依赖精确的数学模型，面对真实机械系统中的执行器延迟、输出力饱和等非线性约束时效果明显下降。强化学习（RL）通过与环境交互自主学习最优策略，无需精确模型，理论上对非线性约束具有更强的适应能力。

### 方案对比

| 方法 | 核心思路 | 优点 | 缺点 |
|:---|:---|:---|:---|
| 🔴 **PID** | 线性状态反馈 | 简单可靠、工业成熟 | 参数整定依赖经验，延迟下易振荡 |
| 🟠 **LQR** | Riccati 方程最优解 | 数学最优、理论完备 | 模型失配时性能退化严重 |
| 🔵 **DQN** | 深度网络 + 均匀回放 | 无需模型、自适应 | 样本效率低，临界状态学习不充分 |
| 🟢 **PER-DQN** | 优先经验回放 + IS 修正 | 收敛更快、更稳定 | 超参数增加，需额外调参 |

### 本项目方案

> 🎯 **约束仿真环境 + 四算法对比 + 三组实验 + Gradio 答辩界面**

- **Step 1** — 构建带机械约束的扩展 CartPole 环境（延迟 / 饱和 / 噪声可配置）
- **Step 2** — 实现 PID / LQR / DQN / PER-DQN 四种控制算法，统一接口可互换
- **Step 3** — 运行三组系统实验，生成 13 张图表、CSV 日志、模型权重
- **Step 4** — 启动 Gradio Web 界面，7 Tab 展示全部实验结果与实时仿真

---

## 1.2 目录结构

```
cartpole_rl/
│
├── 📄 main.py                         # 实验运行统一入口（~217 行）
├── 🖥️ app.py                          # 答辩展示界面（~1132 行）
├── 📋 requirements.txt                # Python 依赖包列表
│
├── 📁 envs/
│   └── cartpole_constrained.py        # 带约束扩展环境（~283 行）★
│
├── 📁 agents/
│   ├── pid_agent.py                   # PID 控制器（~101 行）
│   ├── lqr_agent.py                   # LQR 最优控制器（~136 行）
│   ├── dqn_agent.py                   # 标准 DQN（~309 行）
│   └── per_dqn_agent.py              # PER-DQN（~249 行）★★ 核心创新
│
├── 📁 experiments/
│   ├── train_utils.py                 # 通用训练 / 评估 / 轨迹收集（~208 行）
│   ├── exp1_comparison.py             # 实验一：四算法对比（~287 行）
│   ├── exp2_ablation.py               # 实验二：消融实验（~220 行）
│   └── exp3_sensitivity.py            # 实验三：参数敏感性（~280 行）
│
├── 📁 utils/
│   ├── replay_buffer.py               # 经验回放缓冲区（~404 行）
│   └── logger.py                      # 训练日志 + 绘图函数（~438 行）
│
└── 📁 results/                        # 运行后自动生成
    ├── logs/       (*.csv + *.json)
    ├── figures/    (13 张 *.png)
    └── models/     (*.pth)
```

---

## 1.3 依赖

```bash
pip install -r requirements.txt
```

| 库 | 版本 | 用途 |
|:---|:---|:---|
| `gymnasium` | == 0.29.1 | CartPole-v1 仿真环境 |
| `torch` | >= 2.0.0 | 深度神经网络（Q 网络） |
| `numpy` | >= 1.24.0 | 数组运算与随机数 |
| `scipy` | >= 1.10.0 | LQR Riccati 方程求解 |
| `matplotlib` | >= 3.7.0 | 全部实验图表绘制 |
| `gradio` | >= 4.0.0 | Web 答辩展示界面 |
| `pandas` | >= 2.0.0 | 界面数据表展示 |

---

## 1.4 系统架构

```
┌──────────────────────────────────────────────────────────────────┐
│                      main.py  统一入口                            │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────────┐ │
│  │ --quick-test │  │   --demo     │  │ --exp 1 / 2 / 3 / all   │ │
│  │  快速验证     │  │  演示模式    │  │  运行指定实验            │ │
│  └──────┬───────┘  └──────┬───────┘  └───────────┬─────────────┘ │
└─────────┼─────────────────┼──────────────────────┼───────────────┘
          ▼                 ▼                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                        ⚙️ 算法层                                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐       │
│  │ PIDAgent │ │ LQRAgent │ │ DQNAgent │ │ PERDQNAgent ★│       │
│  │ 经典控制  │ │ 最优控制  │ │ 深度强化  │ │ 优先经验回放  │       │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────┘       │
├─────────────────────────────────────────────────────────────────┤
│                        🌍 环境层                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │         CartPoleConstrainedEnv (gym.Wrapper)              │   │
│  │  ├── 执行器延迟 (deque 缓冲区, tau_delay 可配)            │   │
│  │  ├── 力饱和 (修改 force_mag, force_max 可配)              │   │
│  │  └── 传感器噪声 (Gaussian, obs_noise_std 可配)            │   │
│  └──────────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│                        🧪 实验层                                  │
│  ┌────────────────┐ ┌────────────────┐ ┌────────────────────┐   │
│  │ exp1_comparison│ │ exp2_ablation  │ │ exp3_sensitivity   │   │
│  │ 算法对比实验    │ │ 消融实验       │ │ 参数敏感性分析      │   │
│  └────────────────┘ └────────────────┘ └────────────────────┘   │
└──────────────────────────┬──────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    📊 results/ 输出目录                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐       │
│  │ logs/*.csv   │  │ figures/*.png│  │  models/*.pth    │       │
│  │ 训练日志      │  │  13 张图表   │  │  4 个模型权重    │       │
│  └──────────────┘  └──────────────┘  └──────────────────┘       │
└──────────────────────────┬──────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                  🖥️  app.py  Gradio Web UI                        │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐           │
│  │📋 总览   │ │📊 对比   │ │🔬 消融   │ │📉 敏感   │           │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘           │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐                        │
│  │🖼️ 画廊  │ │⚙️ 控制台 │ │🎮 演示   │   7 Tab 纯读取          │
│  └──────────┘ └──────────┘ └──────────┘                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## 1.5 ✨ 创新点

### 🏅 创新一：优先经验回放 DQN（PER-DQN）

标准 DQN 对所有历史经验等概率采样，在约束环境中大量算力浪费在已掌握的"安全状态"上。本项目引入 **优先经验回放（Prioritized Experience Replay, PER）**，根据 TD 误差分配采样优先级：

<p align="center">
  <img src="https://img.shields.io/badge/采样概率-P(i)=pᵢᵅ/Σpⱼᵅ-blue?style=flat-square" alt="采样概率公式">
  <img src="https://img.shields.io/badge/优先级-pᵢ=|δᵢ|+ε-orange?style=flat-square" alt="优先级公式">
  <img src="https://img.shields.io/badge/IS权重-wᵢ=(N·P(i))^(-β)-green?style=flat-square" alt="IS权重公式">
</p>

> 💡 **关键参数**：α=0.6（优先级指数），β 从 0.4 线性退火到 1.0（IS 修正），SumTree 线段树实现 O(log N) 的采样和更新

TD 误差大的"临界状态"经验被优先学习，在约束环境中收敛更快、性能更稳定。

### 🏅 创新二：带机械约束的扩展仿真环境

基于 `gym.Wrapper` 扩展 CartPole-v1，增加三种可配置约束：

| 约束类型 | 参数 | 实现方式 | 物理含义 |
|:---|:---|:---|:---|
| ⏱️ 执行器一阶延迟 | `tau_delay`（秒） | `deque` 环形缓冲区 | 电机响应迟滞 |
| 🔒 输出力饱和 | `force_max`（牛顿） | 修改 `env.unwrapped.force_mag` | 电机最大输出力受限 |
| 📡 传感器高斯噪声 | `obs_noise_std` | `np.random.normal()` 加噪 | 陀螺仪/编码器测量误差 |

> 🏭 提供 4 个工厂函数：`make_ideal_env()` · `make_delayed_env()` · `make_saturated_env()` · `make_full_constrained_env()`


# 2. 如何使用

## 2.1 环境配置

<table>
<tr>
<th width="50%">☁️ 方案 A：AutoDL 云服务器（推荐）</th>
<th width="50%">💻 方案 B：Windows 本地</th>
</tr>
<tr>
<td>

**GPU 训练，速度约为本地的 5 倍**

```bash
# 1. 注册 autodl.com，租用 RTX 3090
#    镜像选 PyTorch 2.1.0 + Python 3.10
# 2. JupyterLab → Terminal，上传并解压
cd /root
unzip cartpole_rl_project.zip
cd cartpole_rl

# 3. 安装依赖（约 2 分钟）
pip install -r requirements.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 验证
python -c "import gymnasium, torch, gradio; \
  print('✅ 全部依赖安装成功！')"
```

</td>
<td>

```bash
# 1. 安装 Python 3.10/3.11
#    ⚠️ 务必勾选 "Add Python to PATH"
#    https://www.python.org/downloads/

# 2. 解压项目，在目录下打开终端
cd D:\毕设\cartpole_rl

# 3. 安装依赖（约 5~10 分钟）
pip install -r requirements.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 验证
python -c "import gymnasium, torch, gradio; \
  print('✅ 全部依赖安装成功！')"
```

</td>
</tr>
</table>

---

## 2.2 快速验证

在运行完整实验前，先验证所有模块可正常工作（约 1~2 分钟）：

```bash
python main.py --quick-test
```

> ✅ 全部显示 ✓ 即为通过，同时会显示当前计算设备（GPU / CPU）

---

## 2.3 运行实验

```bash
python main.py --exp all        # 运行全部实验（推荐）
python main.py --exp 1          # 仅实验一：算法对比
python main.py --exp 2          # 仅实验二：消融实验
python main.py --exp 3          # 仅实验三：参数敏感性
python main.py --demo           # 演示模式（训练 + 渲染，需显示器）
```

| 命令 | 内容 | 🖥️ CPU | 🚀 GPU | 产物 |
|:---|:---|:---|:---|:---|
| `--quick-test` | 快速验证 | ~1 min | ~1 min | 终端输出 |
| `--exp 1` | 算法对比 | ~15 min | ~5 min | 4 模型 + 5 图 + 2 日志 |
| `--exp 2` | 消融实验 | ~30 min | ~8 min | 2 图 + 5 日志 |
| `--exp 3` | 参数敏感性 | ~1 h | ~20 min | 6 图 + 1 JSON |
| `--exp all` | **全部实验** | **~1.5 h** | **~35 min** | **全部产物** |

---

## 2.4 启动答辩界面

```bash
python app.py
```

启动后浏览器打开 **http://127.0.0.1:7860**。

> 🔗 **AutoDL 远程访问**：实例页面 → 「自定义服务」→ 端口 `7860` → 创建 → 复制公网地址

> ⚠️ **注意**：界面本身不做任何训练，仅读取 `results/` 中的已有文件。必须先运行实验生成结果，界面才有内容可展示。

---

## 2.5 界面功能介绍

| # | 名称 | 内容 | 🎤 答辩用途 |
|:---:|:---|:---|:---|
| 1 | 📋 项目总览 | 研究背景、创新点、环境约束示意 | 开场介绍（1~2 min） |
| 2 | 📊 实验一：算法对比 | 训练曲线 ×2、柱状图 ×2、轨迹图、数据表 | 核心结果展示（2~3 min） |
| 3 | 🔬 实验二：消融实验 | 5 变体对比曲线、柱状图、数值表 | 验证创新有效性（1~2 min） |
| 4 | 📉 实验三：参数敏感性 | 下拉切换 6 参数折线图、最优参数表 | 系统性分析（1 min） |
| 5 | 🖼️ 图表画廊 | 全部结果图一览，支持放大/下载 | 截图插入论文 |
| 6 | ⚙️ 训练控制台 | 参数滑块 + 历史日志曲线回放 | 展示训练配置 |
| 7 | 🎮 控制演示 | 加载模型 + 选择环境 + 仿真轨迹 | **现场互动亮点**（~30 s） |

> 🎯 **答辩推荐顺序**：Tab 1 → Tab 2 → Tab 3 → Tab 4 → Tab 7


# 3. 实验设计与评价指标

## 3.1 实验一：算法对比

对比 **PID / LQR / DQN / PER-DQN** 在理想环境与约束环境下的控制性能。

| ⚙️ 参数 | 配置值 |
|:---|:---|
| RL 训练轮数 | 600 episode |
| 测试轮数 | 100 episode |
| 约束环境 | τ = 0.1s, F_max = 8N |
| RL 超参数 | lr = 5e-4, γ = 0.99, ε: 1.0 → 0.01, batch = 64 |

<details>
<summary>📦 输出图表清单（5 张）</summary>

| 文件名 | 内容 |
|:---|:---|
| `exp1_training_curve_ideal.png` | 理想环境 DQN vs PER-DQN 训练曲线 |
| `exp1_training_curve_constrained.png` | 约束环境 DQN vs PER-DQN 训练曲线 |
| `exp1_comparison_bar_ideal.png` | 理想环境四算法性能柱状图 |
| `exp1_comparison_bar_constrained.png` | 约束环境四算法性能柱状图 |
| `exp1_state_trajectory.png` | 各算法状态轨迹对比（固定初始状态） |

</details>

---

## 3.2 实验二：消融实验

逐一去除 PER-DQN 各组件，验证每个设计的贡献。所有变体在 **约束环境** 下测试。

| 变体 | 改动 | 🔍 验证目标 |
|:---|:---|:---|
| 🟢 **PER-DQN（完整版）** | α = 0.6, β 退火 | 对照组基线 |
| 🔴 w/o PER | 均匀采样（退化为标准 DQN） | 验证 PER 有效性 |
| 🔵 Low-α（0.3） | 弱优先级，接近均匀分布 | 验证 α 取值合理性 |
| 🔴 High-α（0.9） | 过强优先级，多样性不足 | 验证过度优先的弊端 |
| 🟠 No-β 退火 | β 固定为 1.0 | 验证 IS 修正的必要性 |

<details>
<summary>📦 输出图表清单（2 张）</summary>

- `exp2_ablation_training_curve.png` — 五变体训练曲线叠加
- `exp2_ablation_bar.png` — 水平柱状图，颜色含义：🟢 完整版 | 🔵 接近基线 | 🔴 明显下降

</details>

---

## 3.3 实验三：参数敏感性

扫描 **6 个关键参数**，分析各参数对 PER-DQN 性能的影响规律。每个参数值训练 400 episode，测试 100 episode。

| 分组 | 参数 | 📐 扫描范围 |
|:---|:---|:---|
| 🌍 环境约束 | 延迟 τ | 0.00, 0.05, 0.10, 0.15, 0.20 s |
| 🌍 环境约束 | 力饱和 F_max | 4.0, 6.0, 8.0, 10.0 N |
| 🎯 PER 参数 | 优先级指数 α | 0.2, 0.4, 0.6, 0.8 |
| 🎯 PER 参数 | 折扣因子 γ | 0.90, 0.95, 0.97, 0.99 |
| 🧠 网络超参 | 学习率 lr | 1e-4, 5e-4, 1e-3, 5e-3 |
| 🧠 网络超参 | 目标网络更新频率 | 50, 100, 200, 500 步 |

> 📈 输出 6 张敏感性折线图，红点标注最优值

---

## 3.4 评价指标

| 指标 | 计算方式 | 📌 说明 |
|:---|:---|:---|
| 🎯 **平均奖励** | 100 轮测试奖励均值 | 主要指标，存活步数越高越好 |
| 📊 **标准差** | 100 轮奖励标准差 | 稳定性指标，越小越稳定 |
| ✅ **成功率** | 奖励 ≥ 195 的轮次占比 | CartPole 官方"已解决"标准 |
| ⚡ **收敛速度** | 连续 20 轮均值 ≥ 195 的首个 episode | 衡量 RL 算法学习效率 |
| 📉 **性能变化** | 消融变体 vs 完整版的差值 | 越负说明去除的模块越重要 |

---

## 3.5 输出产物

运行 `python main.py --exp all` 后完整的 `results/` 目录结构：

```
results/
├── 📁 figures/                               13 张图表
│   ├── exp1_training_curve_ideal.png         实验一 · 理想环境训练曲线
│   ├── exp1_training_curve_constrained.png   实验一 · 约束环境训练曲线
│   ├── exp1_comparison_bar_ideal.png         实验一 · 理想环境柱状图
│   ├── exp1_comparison_bar_constrained.png   实验一 · 约束环境柱状图
│   ├── exp1_state_trajectory.png             实验一 · 状态轨迹对比
│   ├── exp2_ablation_training_curve.png      实验二 · 消融训练曲线
│   ├── exp2_ablation_bar.png                 实验二 · 消融柱状图
│   └── exp3_sensitivity_*.png                实验三 · 6 张参数敏感性图
│
├── 📁 logs/                                  数据文件
│   ├── dqn_ideal.csv                         DQN 理想环境训练日志
│   ├── dqn_constrained.csv                   DQN 约束环境训练日志
│   ├── per_dqn_ideal.csv                     PER-DQN 理想环境训练日志
│   ├── per_dqn_constrained.csv               PER-DQN 约束环境训练日志
│   ├── exp2_*.csv                            消融实验各变体训练日志 ×5
│   ├── exp1_results.json                     实验一结构化的数值结果
│   ├── exp2_ablation_results.json            实验二结构化的数值结果
│   └── exp3_sensitivity_results.json         实验三结构化的数值结果
│
└── 📁 models/                                4 个模型权重
    ├── dqn_ideal.pth                         DQN 理想环境
    ├── dqn_constrained.pth                   DQN 约束环境
    ├── per_dqn_ideal.pth                     PER-DQN 理想环境
    └── per_dqn_constrained.pth               PER-DQN 约束环境
```


# 4. 开发说明

## 4.1 约束环境实现

| 设计要点 | 实现细节 |
|:---|:---|
| 🧩 **Wrapper 模式** | 继承 `gym.Wrapper`，复用原版 CartPole-v1 物理仿真，仅在动作和观测层插入约束 |
| ⏱️ **延迟实现** | `collections.deque(maxlen=delay_steps)`，初始填充 0，当前动作 append → 最旧动作 pop 并执行 |
| 🔒 **力饱和实现** | 直接修改 `env.unwrapped.force_mag`（原版固定为 ±10N） |
| 📡 **噪声注入** | `np.random.normal(0, std, size=4)` 作用于全部 4 个状态变量 |
| 🔍 **参数可查询** | `info` 字典和 `get_constraint_info()` 均返回约束配置，便于实验记录 |

## 4.2 PER 采样机制

| 设计要点 | 实现细节 |
|:---|:---|
| 🌳 **SumTree** | 完全二叉树存储，叶子存优先级、内部存子树之和；根节点 = Σpᵢ；O(log N) 采样和更新 |
| 🎯 **分层采样** | [0, total] 均匀切分 batch_size 段，每段内随机取值后 SumTree 查找 → 保证优先级采样 + 避免重复 |
| ⚖️ **IS 权重归一化** | 除以 max(w) 使权重 ≤ 1，稳定梯度 |
| 📈 **β 线性退火** | `β = min(1.0, β₀ + (1 − β₀) × frame / beta_frames)` |
| 🆕 **新经验优先级** | 取当前 `max_priority^α`，确保新经验至少被采样一次 |

## 4.3 经典控制器集成

| 控制器 | 实现细节 |
|:---|:---|
| 🔴 **PID** | 无积分项的 PD 控制器（CartPole 自然不稳定，积分项反而不利）；Kp_θ=25, Kd_θ=5, Kp_x=1, Kd_x=2 |
| 🟠 **LQR** | 线性化动力学（θ=0）→ 构造 A/B 矩阵 → `scipy.linalg.solve_continuous_are()` → K = R⁻¹BᵀP；Q 对角阵角度权重最大（10.0）；scipy 不可用时回退预计算 K 值 |
| 🔗 **统一接口** | 所有 agent 实现 `select_action(state) → action`，经典控制器同走 `evaluate_agent()` 评估流程 |

## 4.4 界面设计

| 设计要点 | 实现细节 |
|:---|:---|
| 🧱 **Gradio Blocks API** | 组件式构建，支持 Row / Column 嵌套复杂布局 |
| 📖 **纯读取模式** | 界面加载时仅扫描 `results/` 目录，不实例化任何训练对象 |
| 🎨 **Matplotlib Agg 后端** | `matplotlib.use("Agg")`，服务器无显示器时正常生成图表 |
| 🌐 **中文字体兼容** | Windows → Microsoft YaHei，Linux → DejaVu Sans 回退 |
| 🔒 **模型推理隔离** | Tab 7 独立加载 `.pth` → eval 模式纯前向传播，不做梯度计算 |
| 🏃 **懒加载** | 数据表格和图表均通过函数引用（`fn=`），点击刷新时才重新读取文件 |


---

<p align="center">
  <sub>最后更新：2026 年 7 月</sub>
</p>
