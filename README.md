# 经典 3A 语音前端学习 Demo (AEC → NS → AGC)

纯 NumPy 手写实现的最小可运行 3A 语音前端原理演示，通过合成的「稳态底噪 + 远端回声 + 忽大忽小近端语音」场景，直观验证每个模块的原理、数值指标与链路顺序。

## 链路与顺序

```text
远端参考信号 x(n) ──────────┐
                            ▼
麦克风信号 d(n) ──▶ [1. AEC 回声消除] ──▶ [2. NS 降噪] ──▶ [3. AGC 自动增益] ──▶ 输出
  (近端+回声+底噪)      NLMS 自适应滤波     STFT 维纳滤波    包络跟踪+门限+软限幅
```

**为什么必须是 `AEC → NS → AGC`？**
- **AEC 必须在最前**：NLMS 依赖「扬声器 → 麦克风」是线性（或缓变）通道的假设。若先经过 NS（非线性频谱抑制）或 AGC（时变增益），回声与参考信号的线性关系被破坏，自适应滤波难以收敛（脚本内置了 `NS → AGC → AEC` 对照实验）。
- **NS 在 AGC 之前**：先抑制底噪再放大音量，否则 AGC 会把安静段底噪同步放大（呼吸效应）。
- **AGC 在最后**：拉齐远近说话音量，并通过软限幅保证输出不削波。

## 模块核心公式与简化假设

1. **AEC (`aec_nlms`)**
   - 原理：$$\hat{y}[n] = \mathbf{w}^T \mathbf{x}[n], \quad e[n] = d[n] - \hat{y}[n], \quad \mathbf{w} \leftarrow \mathbf{w} + \frac{\mu\, e[n]}{\|\mathbf{x}[n]\|^2 + \varepsilon} \mathbf{x}[n]$$
   - 正则化项 $\varepsilon$：在远端音节低谷能量变小时，防止分母过小把背景噪声放大并吹偏滤波器权重。
   - 简化假设：测试场景为单讲（回声段无近端说话）。当远端静音时权重自动冻结；真实双讲场景需要额外加入双讲检测（DTD）并在双讲时冻结更新。

2. **NS (`ns_wiener`)**
   - 原理：周期 $\sqrt{\text{Hann}}$ 窗 STFT/ISTFT（机器精度重建），基于 Ephraim–Malah Decision-Directed 估计先验信噪比 $\xi$，再套用维纳增益 $G = \max\!\left(\frac{\xi}{\xi + 1}, G_{\text{floor}}\right)$。
   - 简化假设：用开头 `noise_init_s` 秒纯噪声段估计稳态噪声功率谱 `noise_psd`（真实系统需配合 MCRA / 最小值跟踪适应非稳态噪声）。

3. **AGC (`agc_compressor`)**
   - 原理：非对称 Attack/Release RMS 包络跟踪 → 噪声门限（低于 `noise_gate` 保持增益 1.0）→ 增益平滑 → $C^1$ 光滑 `tanh` 软限幅（峰值收敛于 `ceiling = 0.95`）。

## 快速运行

```bash
# 运行 Demo：打印量化指标、生成对比图和可试听 WAV
.venv/bin/python demo_3a.py

# 运行自动化验证测试（5 项定量断言）
.venv/bin/python test_3a.py
```

## 输出文件 (`output/`)

| 文件 | 说明 |
| --- | --- |
| `0_far_end.wav` | 远端参考播放信号 |
| `1_mic_input.wav` | 麦克风原始输入（近端 + 回声 + 底噪） |
| `2_after_aec.wav` | 经 NLMS 回声消除后 |
| `3_after_ns.wav` | 经 STFT 维纳滤波降噪后 |
| `4_after_agc.wav` | 经 AGC 自动增益与软限幅后 |
| `ref_near_end_clean.wav` | 纯净近端参考信号（仅用于对比） |
| `comparison.png` | 4 阶段波形 + STFT 语谱图对比（4×2） |
