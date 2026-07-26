# cartpole_rl
基于强化学习的自平衡小车仿真控制系统，集成 PID / LQR / DQN / PER-DQN 四种控制算法与 Gradio 答辩展示界面。  
本项目面向毕设答辩场景，构建带机械约束的扩展 CartPole 仿真环境（执行器延迟 + 力饱和 + 传感器噪声），实现优先经验回放 DQN（PER-DQN）改进算法，设计三组系统实验（算法对比 / 消融实验 / 参数敏感性），开发 7 Tab 可视化 Web 界面，验证 RL 方法在非线性约束场景下相对传统控制的优势。  
项目覆盖环境构建→算法实现→实验运行→结果展示的完整管线，所有输出（图表/日志/模型）自动保存到 `results/` 目录。

# 时间表
#### 2026.01
完成文献调研，确定技术路线（DQN + PER + 约束环境）  
#### 2026.02
完成约束扩展环境 `cartpole_constrained.py`（~283行）与 PID/LQR 控制器  
#### 2026.03 上旬
完成 DQN 智能体 `dqn_agent.py`（~309行）与经验回放缓冲区（均匀+SumTree PER）  
#### 2026.03 中旬
完成 PER-DQN 智能体 `per_dqn_agent.py`（~249行），核心创新点的算法实现  
#### 2026.03 下旬
完成三组实验脚本（exp1~3）与通用训练/评估/绘图工具  
#### 2026.04 上旬
完成 Gradio 答辩展示界面 `app.py`（~1132行），7 Tab 交互式 Web UI  
#### 2026.04 中旬
AutoDL 云端部署验证，完成全部实验运行与结果图表生成  
#### 2026.05
撰写毕设说明书，界面与实验最终打磨

# 目录
<a href="#1-项目介绍">1 项目介绍</a>  
- <a href="#11-关于自平衡小车控制">1.1 关于自平衡小车控制</a>  
- <a href="#12-目录结构">1.2 目录结构</a>  
- <a href="#13-依赖">1.3 依赖</a>  
- <a href="#14-系统架构">1.4 系统架构</a>  
- <a href="#15-创新点">1.5 创新点</a>

<a href="#2-如何使用">2 如何使用</a>  
- <a href="#21-环境配置">2.1 环境配置</a>  
- <a href="#22-快速验证">2.2 快速验证</a>  
- <a href="#23-运行实验">2.3 运行实验</a>  
- <a href="#24-启动答辩界面">2.4 启动答辩界面</a>  
- <a href="#25-界面功能介绍">2.5 界面功能介绍</a>

<a href="#3-实验设计与评价指标">3 实验设计与评价指标</a>  
- <a href="#31-实验一算法对比">3.1 实验一：算法对比</a>  
- <a href="#32-实验二消融实验">3.2 实验二：消融实验</a>  
- <a href="#33-实验三参数敏感性">3.3 实验三：参数敏感性</a>  
- <a href="#34-评价指标">3.4 评价指标</a>  
- <a href="#35-输出产物">3.5 输出产物</a>

<a href="#4-开发说明">4 开发说明</a>  
- <a href="#41-约束环境实现">4.1 约束环境实现</a>  
- <a href="#42-per-采样机制">4.2 PER 采样机制</a>  
- <a href="#43-经典控制器集成">4.3 经典控制器集成</a>  
- <a href="#44-界面设计">4.4 界面设计</a>

<a href="#5-已知问题">5 已知问题</a>


# 1 项目介绍
## 1.1 关于自平衡小车控制
自平衡小车（CartPole）是控制领域最经典的欠驱动系统，其结构等价于倒立摆，具有**非线性、欠驱动、强耦合**的特点。该系统被广泛用作验证控制算法的标准测试平台。传统控制方法（PID、LQR）依赖精确的数学模型，面对真实机械系统中的执行器延迟、输出力饱和等非线性约束时效果明显下降。强化学习（RL）通过与环境交互自主学习最优策略，无需精确模型，理论上对非线性约束具有更强的适应能力。

目前常见的方案对比：

| 方法名称 | 相关要点 |
| ------ | ------ |
| PID 控制 | 工程应用最广泛，参数整定依赖经验，非线性和延迟下易振荡 |
| LQR 最优控制 | 基于线性化模型求解 Riccati 方程，模型失配时性能退化 |
| 标准 DQN | 深度网络 + 均匀经验回放，样本效率低，临界状态学习不充分 |
| PER-DQN（本项目） | 优先经验回放 + IS 权重修正，约束环境下收敛更快、更稳定 |

本项目使用**约束仿真环境 + 四算法对比 + 三组实验 + Gradio 答辩界面**的方案：
- Step 1：构建带机械约束的扩展 CartPole 环境（延迟/饱和/噪声可配置）
- Step 2：实现 PID / LQR / DQN / PER-DQN 四种控制算法，统一接口可互换
- Step 3：运行三组系统实验，生成 13 张图表、CSV 日志、模型权重
- Step 4：启动 Gradio Web 界面，7 Tab 展示全部实验结果与实时仿真

## 1.2 目录结构
| 序号 | 文件/目录 | 说明 |
| ------ | ------ | ------ |
| 1 | `main.py` | 实验运行统一入口（~217行），支持 --exp / --demo / --quick-test |
| 2 | `app.py` | 答辩展示界面（~1132行），Gradio Web UI，7 Tab，纯读取不训练 |
| 3 | `requirements.txt` | Python 依赖包列表 |
| 4 | `envs/cartpole_constrained.py` | 带约束扩展环境（~283行），gym.Wrapper 实现 |
| 5 | `agents/pid_agent.py` | PID 控制器（~101行），线性状态反馈 + 经验参数 |
| 6 | `agents/lqr_agent.py` | LQR 最优控制器（~136行），Riccati 方程求解 |
| 7 | `agents/dqn_agent.py` | 标准 DQN（~309行），QNetwork + 目标网络 + 均匀回放 |
| 8 | `agents/per_dqn_agent.py` | PER-DQN（~249行），优先经验回放 + IS 权重修正【核心创新】 |
| 9 | `experiments/train_utils.py` | 通用训练/评估/轨迹收集函数（~208行） |
| 10 | `experiments/exp1_comparison.py` | 实验一：四算法对比（~287行） |
| 11 | `experiments/exp2_ablation.py` | 实验二：消融实验（~220行） |
| 12 | `experiments/exp3_sensitivity.py` | 实验三：参数敏感性（~280行） |
| 13 | `utils/replay_buffer.py` | 经验回放缓冲区（~404行），均匀采样 + SumTree PER |
| 14 | `utils/logger.py` | 训练日志 + 6种绘图函数（~438行） |
| 15 | `results/` | 运行后生成：logs/*.csv、figures/*.png、models/*.pth |

## 1.3 依赖
```
pip install -r requirements.txt
```

| 库 | 版本要求 | 用途 |
| ------ | ------ | ------ |
| gymnasium | ==0.29.1 | CartPole-v1 仿真环境 |
| torch | >=2.0.0 | 深度神经网络（Q 网络） |
| numpy | >=1.24.0 | 数组运算与随机数 |
| scipy | >=1.10.0 | LQR Riccati 方程求解 |
| matplotlib | >=3.7.0 | 全部实验图表绘制 |
| gradio | >=4.0.0 | Web 答辩展示界面 |
| pandas | >=2.0.0 | 界面数据表展示 |

## 1.4 系统架构
```
main.py (CLI 入口)
    │
    ├── --quick-test ──→ 快速验证（30轮训练，验证所有模块可运行）
    ├── --demo ────────→ 演示模式（300轮训练 + 渲染）
    └── --exp 1/2/3/all → 实验运行
                              │
    ┌─────────────────────────┼─────────────────────────┐
    │                         ▼                         │
    │  envs/                   agents/                  │
    │  cartpole_constrained    pid_agent                │
    │  ├── CartPoleConstrainedEnv  lqr_agent            │
    │  ├── 执行器延迟 (deque)     dqn_agent             │
    │  ├── 力饱和 (force_mag)     per_dqn_agent  ★      │
    │  └── 传感器噪声 (Gaussian)                        │
    │                         │                         │
    │                    experiments/                    │
    │                    ├── train_utils                │
    │                    ├── exp1_comparison             │
    │                    ├── exp2_ablation               │
    │                    └── exp3_sensitivity            │
    │                         │                         │
    │                    utils/                          │
    │                    ├── replay_buffer (SumTree)     │
    │                    └── logger (TrainingLogger)     │
    └─────────────────────────┬─────────────────────────┘
                              ▼
                    results/
                    ├── logs/       (*.csv + *.json)
                    ├── figures/    (13张 *.png)
                    └── models/     (*.pth)
                              │
                              ▼
                    app.py (Gradio Web UI)
                    读取 results/，7 Tab 展示
                    ├── Tab 1 · 项目总览
                    ├── Tab 2 · 实验一：算法对比
                    ├── Tab 3 · 实验二：消融实验
                    ├── Tab 4 · 实验三：参数敏感性
                    ├── Tab 5 · 图表画廊
                    ├── Tab 6 · 训练控制台
                    └── Tab 7 · 控制演示
```

## 1.5 创新点

### 创新一：优先经验回放 DQN（PER-DQN）
标准 DQN 对所有历史经验等概率采样，在约束环境中大量算力浪费在已掌握的"安全状态"上。本项目引入优先经验回放（Prioritized Experience Replay, PER），根据 TD 误差分配采样优先级：

```
采样概率  P(i) = pᵢᵅ / Σ pⱼᵅ        (α=0.6)
优先级    pᵢ  = |δᵢ| + ε            (δ为TD误差，ε=1e-5)
IS权重   wᵢ  = (N·P(i))^(-β)       (β从0.4退火到1.0)
```

TD 误差大的"临界状态"经验被优先学习，在约束环境中收敛更快、性能更稳定。Sum Tree 线段树实现 O(log N) 采样和更新。

### 创新二：带机械约束的扩展仿真环境
基于 `gym.Wrapper` 扩展 CartPole-v1，增加三种可配置约束：

| 约束类型 | 参数 | 实现方式 | 物理含义 |
| ------ | ------ | ------ | ------ |
| 执行器一阶延迟 | `tau_delay`（秒） | deque 缓冲区，延迟 N 步执行 | 电机响应迟滞 |
| 输出力饱和 | `force_max`（牛顿） | 修改 env.unwrapped.force_mag | 电机最大输出力受限 |
| 传感器高斯噪声 | `obs_noise_std` | np.random.normal() 加噪 | 陀螺仪/编码器测量误差 |


# 2 如何使用
## 2.1 环境配置

### 方案A：AutoDL 云服务器（推荐，GPU 训练快 ~5x）
```
# 1. 注册 autodl.com，租用 RTX 3090 + PyTorch 2.1.0 镜像
# 2. JupyterLab → Terminal，上传并解压项目
cd /root
unzip cartpole_rl_project.zip
cd cartpole_rl

# 3. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 验证
python -c "import gymnasium, torch, gradio, pandas, scipy; print('全部依赖安装成功！')"
```

### 方案B：Windows 本地
```
# 1. 安装 Python 3.10/3.11（务必勾选"Add Python to PATH"）
# 2. 解压项目，在项目目录下打开终端
cd D:\毕设\cartpole_rl

# 3. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 验证
python -c "import gymnasium, torch, gradio, pandas, scipy; print('全部依赖安装成功！')"
```

## 2.2 快速验证
在运行完整实验前，先验证所有模块可正常工作（约 1~2 分钟）：
```
python main.py --quick-test
```
输出全部显示 ✓ 即为通过，同时会显示当前计算设备（GPU/CPU）。

## 2.3 运行实验
```
# 运行全部实验（推荐，一次性生成所有结果）
python main.py --exp all

# 或单独运行
python main.py --exp 1    # 实验一：算法对比（GPU ~5分钟 / CPU ~15分钟）
python main.py --exp 2    # 实验二：消融实验（GPU ~8分钟 / CPU ~30分钟）
python main.py --exp 3    # 实验三：参数敏感性（GPU ~20分钟 / CPU ~1小时）

# 演示模式（300轮训练 + 渲染，需要显示器）
python main.py --demo
```

| 运行模式 | GPU (AutoDL) | CPU (Windows) | 输出内容 |
| ------ | ------ | ------ | ------ |
| `--quick-test` | ~1 分钟 | ~1 分钟 | 终端验证结果 |
| `--exp 1` | ~5 分钟 | ~15 分钟 | 4模型 + 5图 + 2日志 |
| `--exp 2` | ~8 分钟 | ~30 分钟 | 2图 + 5日志 |
| `--exp 3` | ~20 分钟 | ~1 小时 | 6图 + 1 JSON |
| `--exp all` | ~35 分钟 | ~1.5 小时 | 全部产物 |

## 2.4 启动答辩界面
```
python app.py
```
启动后浏览器打开 `http://127.0.0.1:7860`。

> **AutoDL 远程访问**：实例页面 → "自定义服务" → 端口填写 `7860` → 创建 → 复制公网地址。

> ⚠️ 界面本身不做任何训练，仅读取 `results/` 中的已有文件。必须先运行实验生成结果，界面才有内容可展示。

## 2.5 界面功能介绍

| Tab | 名称 | 内容 | 答辩用途 |
| ------ | ------ | ------ | ------ |
| 1 | 📋 项目总览 | 研究背景、创新点、环境约束示意 | 答辩开场介绍 |
| 2 | 📊 实验一：算法对比 | 训练曲线 ×2、柱状图 ×2、轨迹图、数据表格 | 主要实验结果展示 |
| 3 | 🔬 实验二：消融实验 | 变体对比曲线、柱状图、数值表格 | 验证创新有效性 |
| 4 | 📉 实验三：参数敏感性 | 下拉切换 6 组参数折线图、最优参数表 | 系统性参数分析 |
| 5 | 🖼️ 图表画廊 | 全部结果图一览，支持放大/下载 | 截图用于论文 |
| 6 | ⚙️ 训练控制台 | 参数滑块 + 读取已有日志展示曲线 | 展示训练配置 |
| 7 | 🎮 控制演示 | 加载模型 + 选择环境 + 仿真输出状态轨迹 | 答辩现场互动 |

**答辩推荐演示顺序**：Tab 1（1~2min）→ Tab 2（2~3min）→ Tab 3（1~2min）→ Tab 4（1min）→ Tab 7（~30s 互动）


# 3 实验设计与评价指标
## 3.1 实验一：算法对比
对比 **PID / LQR / DQN / PER-DQN** 在理想环境与约束环境下的控制性能。

| 实验参数 | 值 |
| ------ | ------ |
| RL 训练轮数 | 600 episode |
| 测试轮数 | 100 episode |
| 约束环境配置 | τ=0.1s, F_max=8N |
| RL 超参数 | lr=5e-4, γ=0.99, ε(1.0→0.01), batch=64 |

输出图表：
- `exp1_training_curve_ideal.png` — 理想环境训练曲线
- `exp1_training_curve_constrained.png` — 约束环境训练曲线
- `exp1_comparison_bar_ideal.png` — 理想环境性能柱状图
- `exp1_comparison_bar_constrained.png` — 约束环境性能柱状图
- `exp1_state_trajectory.png` — 各算法状态轨迹对比（固定初始状态）

## 3.2 实验二：消融实验
逐一去除 PER-DQN 各组件，验证每个设计的贡献。所有变体在**约束环境**下测试。

| 变体 | 改动 | 验证目标 |
| ------ | ------ | ------ |
| PER-DQN（完整版） | α=0.6, β 退火 | 对照组 |
| w/o PER | 均匀采样（退化为标准 DQN） | 验证 PER 有效 |
| Low-α（0.3） | 弱优先级，接近均匀 | 验证 α 取值合理性 |
| High-α（0.9） | 过强优先级 | 验证过度优先的弊端 |
| No-β 退火 | β 固定为 1.0 | 验证 IS 修正的必要性 |

输出图表：
- `exp2_ablation_training_curve.png` — 五变体训练曲线叠加
- `exp2_ablation_bar.png` — 水平柱状图（绿=完整版，红=明显下降，蓝=接近）

## 3.3 实验三：参数敏感性
扫描 6 个关键参数，分析各参数对 PER-DQN 性能的影响规律。

| 分组 | 参数 | 扫描范围 |
| ------ | ------ | ------ |
| 第1组：环境约束 | 延迟 τ | 0.0, 0.05, 0.10, 0.15, 0.20 s |
| 第1组：环境约束 | 力饱和 F_max | 4.0, 6.0, 8.0, 10.0 N |
| 第2组：PER 参数 | 优先级指数 α | 0.2, 0.4, 0.6, 0.8 |
| 第2组：PER 参数 | 折扣因子 γ | 0.90, 0.95, 0.97, 0.99 |
| 第3组：网络超参 | 学习率 lr | 1e-4, 5e-4, 1e-3, 5e-3 |
| 第3组：网络超参 | 目标网络更新频率 | 50, 100, 200, 500 步 |

每个参数值训练 400 episode，测试 100 episode。输出 6 张敏感性折线图，红点标注最优值。

## 3.4 评价指标

| 指标 | 计算方式 | 说明 |
| ------ | ------ | ------ |
| 平均奖励 | 100 轮测试奖励均值 | 主要指标，存活步数越高越好 |
| 标准差 | 100 轮奖励标准差 | 稳定性指标，越小越稳定 |
| 成功率 | 奖励 ≥195 的比例 | CartPole 官方"解决"标准 |
| 收敛速度 | 首次连续 20 轮均值 ≥195 的 episode | RL 算法学习效率 |
| 性能变化 | 消融变体 vs 完整版的差值 | 越负说明去除的模块越重要 |

## 3.5 输出产物
运行 `python main.py --exp all` 后 `results/` 目录结构：

| 路径 | 内容 |
| ------ | ------ |
| `results/figures/exp1_training_curve_ideal.png` | 实验一：理想环境训练曲线 |
| `results/figures/exp1_training_curve_constrained.png` | 实验一：约束环境训练曲线 |
| `results/figures/exp1_comparison_bar_ideal.png` | 实验一：理想环境柱状图 |
| `results/figures/exp1_comparison_bar_constrained.png` | 实验一：约束环境柱状图 |
| `results/figures/exp1_state_trajectory.png` | 实验一：状态轨迹对比 |
| `results/figures/exp2_ablation_training_curve.png` | 实验二：消融训练曲线 |
| `results/figures/exp2_ablation_bar.png` | 实验二：消融柱状图 |
| `results/figures/exp3_sensitivity_*.png` | 实验三：6 张参数敏感性折线图 |
| `results/logs/*.csv` | 训练日志（episode/reward/steps/loss/avg_q/epsilon） |
| `results/logs/*.json` | 结构化实验结果（供界面读取） |
| `results/models/*.pth` | 训练好的模型权重（4 个） |


# 4 开发说明
## 4.1 约束环境实现
- **Wrapper 模式**：继承 `gym.Wrapper`，直接复用原版 CartPole-v1 物理仿真，只在动作和观测层插入约束逻辑
- **延迟实现**：`collections.deque` 作为环形缓冲区，`maxlen=delay_steps`，初始填充 0（无动作）。当前动作 append 到右侧，左侧最旧动作 pop 出并实际执行
- **力饱和实现**：直接修改 `env.unwrapped.force_mag`，原版固定 ±10N
- **噪声注入**：`np.random.normal(0, std, size=4)`，作用于全部 4 个状态变量
- **参数可查询**：`info` 字典和 `get_constraint_info()` 均返回约束配置，便于实验记录

## 4.2 PER 采样机制
- **SumTree 数据结构**：完全二叉树，叶子节点存优先级，内部节点存子树之和。根节点 = 总优先级 Σpᵢ。采样和更新均为 O(log N)
- **分层采样**：将 [0, total] 均匀切分 batch_size 段，每段内随机取值后 SumTree 查找，既保证优先级采样又避免重复
- **IS 权重归一化**：除以 max(w) 使权重 ≤1，稳定梯度
- **β 线性退火**：`β = min(1.0, β₀ + (1-β₀) × frame / beta_frames)`
- **新经验优先级**：取当前最大优先级 `max_priority^α`，确保新经验至少被采样一次

## 4.3 经典控制器集成
- **PID**：无积分项的 PD 控制器（CartPole 系统自然不稳定，积分项反而不利）。四增益：Kp_θ=25, Kd_θ=5, Kp_x=1, Kd_x=2
- **LQR**：线性化动力学（平衡点 θ=0）→ 构造 A/B 矩阵 → `scipy.linalg.solve_continuous_are()` → K = R⁻¹BᵀP。Q 对角阵角度权重最大（10.0）。scipy 不可用时回退预计算 K 值
- **统一接口**：所有 agent 实现 `select_action(state) → action`，经典控制器同样走 `evaluate_agent()` 评估

## 4.4 界面设计
- **Gradio Blocks API**：组件式构建，支持复杂布局（Row/Column 嵌套）
- **纯读取模式**：界面加载时只扫描 `results/` 目录，不实例化任何训练对象
- **Matplotlib Agg 后端**：`matplotlib.use("Agg")`，服务器无显示器时正常生成图表
- **中文字体兼容**：Windows 优先 Microsoft YaHei，Linux 回退 DejaVu Sans
- **模型推理隔离**：Tab 7 控制演示使用独立进程逻辑，加载 `.pth` 后仅做 eval 模式前向传播
- **懒加载**：数据表格和图表均通过函数引用（`fn=`），点击刷新时才重新读取文件


# 5 已知问题
1. 界面中图表区域在首次运行实验前显示"尚未生成"占位提示，需先运行 `python main.py --exp all` 再刷新
2. AutoDL 云端无法使用 `--demo` 模式的渲染功能（服务器无显示器），仅本地 Windows 支持
3. Windows Conda 环境下可能出现 numpy/torch OpenMP 冲突，已通过 `KMP_DUPLICATE_LIB_OK=TRUE` 规避
4. 实验三（参数敏感性）耗时较长，可通过修改 `N_TRAIN=200` 加速但精度下降
5. matplotlib 中文字体在部分 Linux 系统上可能显示为方框，需额外安装中文字体包
6. Tab 7 控制演示依赖 `results/models/` 中的预训练 `.pth` 文件，模型缺失时需先运行 `--exp 1`
7. Gymnasium 版本锁定 0.29.1，更新版本可能导致 CartPole-v1 内部参数变化（已在该版本验证稳定）
8. PER SumTree 在高容量（>50000）时内存占用较大，默认 buffer_capacity=10000 经实验验证足够

---

*最后更新：2026 年 7 月*
