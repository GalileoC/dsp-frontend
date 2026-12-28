# dsp-frontend — Agent 工作区说明

> 远端仓库 `git@github.com:GalileoC/dsp-frontend.git`，默认分支 `main`。

## 项目是什么

纯 NumPy 手写的**经典 3A 语音前端教学 Demo**：AEC（NLMS 回声消除）→ NS（STFT 维纳滤波降噪）→ AGC（包络跟踪自动增益）。
所有测试信号都在脚本内合成（16 kHz / 6 s / 固定随机种子），仓库里没有真实音频或模型文件。README、注释、docstring 全部是中文。

## 目录

- `demo_3a.py` — 全部实现。用 `# ---` 分隔符分成 7 个编号章节：1 I/O 与指标 → 2 合成测试场景 → 3 AEC → 4 NS → 5 AGC → 6 可视化 → 7 主流程。新代码放进对应章节，沿用同样的分隔符风格。
- `test_3a.py` — 5 项定量断言，直接 `from demo_3a import ...`，自带 `main()`，不依赖 pytest。
- `README.md` — 链路顺序的原理、公式和简化假设。改算法、参数或输出文件时同步更新。
- `output/` — 运行产物（6 个 WAV + `comparison.png`），已 gitignore，不要提交。

## 命令

仓库没有 pyproject / lint / typecheck / CI 配置，只有 README 约定的两条：

```bash
.venv/bin/python test_3a.py   # 自动化验证，5 项断言，约 2 s
.venv/bin/python demo_3a.py   # 打印指标并生成 output/，约 2 s
```

环境：仓库不带 `.venv`，首次运行先 `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`。
系统自带的 `python3` 可能缺 `matplotlib`，不要往系统 / base 环境里装包。
代码需要 Python 3.9+（注解用了内建泛型 `list[...]` / `tuple[...]`）。

## 硬性约束

- **只用 numpy + matplotlib**，音频读写用 stdlib `wave`。“纯 NumPy、不依赖 scipy/librosa” 是项目的核心卖点，不要引入其他第三方库。
- **链路顺序固定为 AEC → NS → AGC**。`test_pipeline_order_matters` 要求错误顺序的残留回声至少高 10 dB；改动任一模块的非线性 / 时变特性时必须保住这一点。
- **`demo_3a.py` 的公开函数就是事实 API**，`test_3a.py` 按名导入：`aec_nlms`（返回 `err, y_hat, w`）、`agc_compressor`（返回 `y, gains`）、`build_test_scene`、`stft` / `istft`、`ns_wiener`、`rms_db` / `snr_db` / `erle_db`。改签名或返回值要同步改测试。
- **保持确定性**：场景用 `np.random.default_rng(42)`，测试阈值依赖这组具体数据。
- `matplotlib.use("Agg")` 必须留在 `import matplotlib.pyplot` 之前（无界面环境出图）。
- 本地工具的状态目录（例如 ZCode 的 `.mimosa/`）未被 gitignore，会出现在 `git status` 里——不要暂存或提交。

## 代码风格

- 注释和 docstring 用中文，标识符用英文，与现状一致。
- 信号统一为一维 `float64`、取值 [-1, 1]、`fs=16000`；STFT 固定 `n_fft=512` / `hop=256`、周期 √Hann 窗。
- 算法参数以带默认值的关键字参数暴露（如 `mu`、`eps`、`gain_floor`、`target_rms`），便于在测试里覆盖。

## 耦合点（改一处要跟着改）

- `build_test_scene` 的分段时刻（0.9 / 1.0 / 2.8 / 3.0 / 4.3 / 4.5 / 5.8 s）、`plot_comparison` 里硬编码的 `boundaries_s`、README 的段落描述，三处必须一致。
- 房间冲激响应 `rir_len = 96` 必须小于 AEC 的 `filter_len = 128`。
- `ns_wiener(noise_init_s=0.6)` 假设开头是纯噪声，必须落在 `noise_only` 段（0–0.9 s）内。噪声谱只是开头 38 帧功率谱的一次性平均，之后不更新，没有 VAD / 噪声跟踪。
- `echo_steady` 段从 1.6 s 起算，是为了跳过 NLMS 的收敛期；AEC 指标不要用 `echo_only` 全段。

## 已知状况

- `test_ns_noise_suppression` 的 `quiet_snr_gain > 5.0` 余量很小（实测 5.13 dB），调 AEC / NS 参数很容易把它压挂；其余断言余量充足。
- 顺序对比只在稳态段成立：回声整段（1.0–2.8 s）里正确链路的 RMS 反而更高，因为 AGC 会把 AEC 收敛期（1.0–1.5 s）的残留回声放大。调 AGC / AEC 时不要用整段下结论。
- `build_test_scene` 的 docstring 里写的电平（0.020 / 0.28 / 0.055）已过期，实际是 0.015 / 0.20 / 0.042；行内注释才是对的。
- 教学级简化是刻意的：只覆盖单讲（无双讲检测 DTD）、噪声谱假设稳态（无 MCRA）、逐样本 Python 循环。除非用户要求，不要“顺手”补这些。
