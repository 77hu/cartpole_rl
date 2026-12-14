<h1 align="center">🤖 cartpole_rl</h1>

<p align="center">
  <b>Prioritized Experience Replay DQN vs. DQN / LQR / PID for Constrained CartPole Control</b><br>
  <em>A reproducible deep reinforcement learning benchmark with ablation studies, hyperparameter sensitivity analysis, and a Gradio results dashboard</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Gymnasium-0.29.1-00897B?logo=openai&logoColor=white" alt="Gymnasium">
  <img src="https://img.shields.io/badge/Gradio-4.0+-F97316?logo=gradio&logoColor=white" alt="Gradio">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

<p align="center">
  <b>English</b> | <a href="README_zh.md">中文文档</a>
</p>

---

## What is cartpole_rl?

**cartpole_rl** is a PyTorch implementation of deep reinforcement learning for the classic **CartPole (inverted pendulum) control problem**, extended with realistic mechanical constraints: **actuator delay** (first-order lag), **force saturation**, and **Gaussian sensor noise**. It benchmarks four controllers under identical conditions — **PER-DQN** (Deep Q-Network with Prioritized Experience Replay), standard **DQN**, **LQR** (Linear-Quadratic Regulator), and **PID** — and ships three systematic experiment suites (algorithm comparison, component ablation, hyperparameter sensitivity) plus a 7-tab **Gradio** web dashboard for interactive result exploration and live policy demos.

The full pipeline is reproducible with a single command — `python main.py --exp all` retrains all agents and regenerates every artifact (13 figures, CSV/JSON logs, and 4 sets of `.pth` model weights) into `results/`.

## ✨ Key Features

- 🔧 **Constrained CartPole environment** — a `gym.Wrapper` over `CartPole-v1` that injects three configurable, physically-motivated constraints:
  | Constraint | Parameter | Implementation | Physical meaning |
  |:---|:---|:---|:---|
  | Actuator delay | `tau_delay` (s) | `deque` ring buffer of past actions | Motor response lag |
  | Force saturation | `force_max` (N) | Overrides `env.unwrapped.force_mag` | Limited actuator authority |
  | Sensor noise | `obs_noise_std` | Gaussian noise on all 4 state variables | Gyro/encoder measurement error |

  Four factory functions cover the full spectrum: `make_ideal_env()`, `make_delayed_env()`, `make_saturated_env()`, `make_full_constrained_env()`.
- 🧠 **PER-DQN with SumTree** — O(log N) prioritized sampling via a segment tree, stratified batch sampling, importance-sampling weight correction with β annealed 0.4 → 1.0, priority exponent α = 0.6, new transitions initialized at max priority.
- 🎛️ **Classical control baselines** — a PD controller (integral term intentionally omitted for the naturally unstable pendulum) and an LQR controller (linearized dynamics + `scipy.linalg.solve_continuous_are`) share the exact same `select_action(state) → action` interface as the RL agents, so all four are evaluated through one identical harness.
- 🧪 **Three experiment suites** — (1) 4-algorithm comparison in ideal vs. constrained worlds, (2) 5-variant ablation of the PER mechanism (w/o PER, low-α 0.3, high-α 0.9, no β-annealing), (3) 6-parameter sensitivity sweeps (delay τ, force limit F_max, α, γ, learning rate, target-network update frequency).
- 📊 **Gradio dashboard** — 7 tabs: project overview, experiment comparison, ablation, sensitivity, figure gallery, training console, and a live control demo that loads trained `.pth` weights and runs closed-loop simulations in the browser.
- 📦 **Fully versioned artifacts** — every run writes training curves (CSV), structured results (JSON), figures (PNG), and model checkpoints (`.pth`) under `results/`, so experiments are auditable and re-plottable without retraining.

## 📈 Benchmark Results

Mean episodic reward over 100 test episodes (600 training episodes, τ = 0.1 s, F_max = 8 N in the constrained world; "solved" = reward ≥ 195, the official Gymnasium CartPole-v1 threshold):

| Controller | Ideal env | Constrained env |
|:---|:---:|:---:|
| PID | **500.0** ± 0.0 (100% solved) | **28.9** ± 5.2 |
| LQR | **500.0** ± 0.0 (100% solved) | 24.5 ± 6.0 |
| DQN | 72.2 ± 10.2 | 20.3 ± 10.1 |
| PER-DQN | 193.5 ± 4.3 (43% solved) | 10.5 ± **0.8** |

**Findings (honest reporting):**

1. **Prioritized replay is a large win over uniform replay**: in the ideal environment, PER-DQN scores **2.7× higher** than standard DQN (193.5 vs 72.2) with 43% solve rate vs 0%, and much lower variance.
2. **Classical control dominates under this training budget**: PID/LQR solve the ideal environment perfectly and remain the strongest baselines under constraints — a useful calibration point that RL is not automatically superior on small, well-modeled problems.
3. **Constraints hurt everyone**: all controllers lose 83–95% of their reward when actuator delay + force saturation are enabled, quantifying exactly how much mechanical non-ideality degrades each paradigm.
4. **PER-DQN is the most behaviorally stable learner** under constraints (std 0.8 vs 10.1 for DQN), at the cost of conservatism.

Raw numbers are regenerated by `python main.py --exp 1` and stored in `results/logs/exp1_results.json`.

## 🚀 Quick Start

```bash
git clone https://github.com/77hu/cartpole_rl.git
cd cartpole_rl

pip install -r requirements.txt

# 1. Smoke-test all modules (~1 min)
python main.py --quick-test

# 2. Run all three experiment suites (~35 min on GPU, ~1.5 h on CPU)
python main.py --exp all

# 3. Launch the Gradio dashboard → http://127.0.0.1:7860
python app.py
```

Individual experiments: `--exp 1` (algorithm comparison), `--exp 2` (ablation), `--exp 3` (sensitivity), `--demo` (train + render a live episode).

### Requirements

| Library | Version | Purpose |
|:---|:---|:---|
| `gymnasium` | == 0.29.1 | CartPole-v1 simulation |
| `torch` | ≥ 2.0.0 | Q-networks |
| `numpy` | ≥ 1.24.0 | Numerics |
| `scipy` | ≥ 1.10.0 | LQR Riccati solve |
| `matplotlib` | ≥ 3.7.0 | Figures |
| `gradio` | ≥ 4.0.0 | Web dashboard |
| `pandas` | ≥ 2.0.0 | Result tables |

## ❓ FAQ

### What is Prioritized Experience Replay (PER)?

PER is an improvement over DQN's uniform experience replay. Instead of sampling past transitions with equal probability, it samples proportionally to the magnitude of their TD error: `P(i) = pᵢ^α / Σⱼ pⱼ^α`, with importance-sampling weights `wᵢ = (N·P(i))^(−β)` to correct the induced bias. Transitions from surprising, high-error states (e.g. the pole near its falling threshold) are replayed more often, so learning budget concentrates where it matters. This repo implements PER with a **SumTree** for O(log N) sampling and update, and anneals β from 0.4 to 1.0 over training.

### Does PER actually improve DQN on CartPole?

In our controlled benchmark, yes for the ideal environment: PER-DQN reaches **193.5 ± 4.3** mean reward vs **72.2 ± 10.2** for uniform-replay DQN (2.7×), with a 43% solve rate. The 5-variant ablation (`python main.py --exp 2`) isolates each design choice: removing PER collapses performance back to the DQN baseline, α = 0.9 (over-prioritization) loses diversity, and disabling β-annealing biases gradients early in training.

### RL vs classical control (PID/LQR) on CartPole — which should I use?

For a well-modeled, lightly-constrained CartPole, **PID or LQR is the better engineering choice**: both achieve a perfect 500 reward in our ideal-environment tests with zero training time. RL becomes interesting when the dynamics are unknown, highly nonlinear, or when the reward encodes tasks that are awkward for hand-tuned controllers. This repo's value is precisely that it measures both paradigms through the *same* evaluation harness, including under actuator delay and force saturation where all methods degrade and the ranking shifts.

### How do you simulate actuator delay in a Gymnasium environment?

Wrap the env and keep a `collections.deque(maxlen=delay_steps)` of recent actions. On each `step()`, append the new action, pop the oldest one, and apply *that* to the underlying physics — modeling a first-order motor lag of `tau_delay` seconds. See `envs/cartpole_constrained.py` for the full `gym.Wrapper` implementation (delay + force saturation + observation noise in one place).

### Which hyperparameters were used for the DQN agents?

Learning rate 5e-4, discount γ = 0.99, ε-greedy annealed 1.0 → 0.01, batch size 64, 600 training episodes, target network synced every 50–500 steps (swept in experiment 3). PER-specific: α = 0.6, β₀ = 0.4 annealed to 1.0. All values are configurable in the experiment scripts and swept in `exp3_sensitivity.py`.

### Can I use this as a teaching / thesis benchmark?

Yes — the repo was built for that. The Gradio dashboard has a dedicated presentation flow (overview → comparison → ablation → sensitivity → live demo), all figures are export-ready PNGs, and every number quoted in the UI is regenerated from `results/` rather than hard-coded. The project is MIT-licensed.

## 🏗️ Project Structure

```
cartpole_rl/
├── main.py                      # Unified CLI entry (quick-test / demo / exp 1-3)
├── app.py                       # Gradio dashboard (7 tabs)
├── requirements.txt
├── envs/
│   └── cartpole_constrained.py  # ★ Constrained CartPole wrapper (delay/saturation/noise)
├── agents/
│   ├── pid_agent.py             # PD controller baseline
│   ├── lqr_agent.py             # LQR optimal-control baseline
│   ├── dqn_agent.py             # Standard DQN
│   └── per_dqn_agent.py         # ★ PER-DQN (SumTree + IS-weight correction)
├── experiments/
│   ├── exp1_comparison.py       # 4-algorithm comparison
│   ├── exp2_ablation.py         # PER component ablation (5 variants)
│   ├── exp3_sensitivity.py      # 6-parameter sensitivity sweeps
│   └── train_utils.py           # Shared train/eval/trajectory utilities
├── utils/
│   ├── replay_buffer.py         # Uniform + prioritized (SumTree) buffers
│   └── logger.py                # CSV logging + plotting
└── results/                     # Generated: logs/ · figures/ · models/
```

## 🛠️ Tech Stack

`Python 3.10+` · `PyTorch` · `Gymnasium (CartPole-v1)` · `NumPy` · `SciPy (Riccati/LQR)` · `Matplotlib` · `Gradio` · `pandas` — deep reinforcement learning, DQN, Prioritized Experience Replay, SumTree, inverted pendulum, classic control (PID/LQR), ablation study, sensitivity analysis.

## 🤝 Contributing

Issues and pull requests are welcome — e.g. new agents (Double DQN, Dueling DQN, PPO, SAC), additional constraints (friction, wind gusts), or CI-based regression benchmarks. See the open issues for ideas.

## 📄 License

MIT © [77hu](https://github.com/77hu)

---

<p align="center">
  If this benchmark saved you time, consider giving it a ⭐ — it helps other people find it.<br>
  <sub>Related reading: <a href="README_zh.md">完整中文文档（含系统架构图、答辩指南与开发说明）</a></sub>
</p>

<p align="center">
  <a href="https://star-history.com/#77hu/cartpole_rl&Date">
    <img src="https://api.star-history.com/svg?repos=77hu/cartpole_rl&type=Date" alt="Star History Chart" width="420">
  </a>
</p>
