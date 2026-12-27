"""
经典 3A 语音前端学习 Demo (AEC -> NS -> AGC)

纯 NumPy 手写核心算法（仅用 stdlib `wave` 写音频、matplotlib 画对比图），
通过合成的远端回声 + 背景底噪 + 忽大忽小的近端人声，直观展示：
  1. AEC (NLMS 自适应滤波)：利用远端参考信号线性抵消声学回声。
  2. NS  (STFT + Decision-Directed 维纳滤波)：估计噪声谱并抑制稳态底噪。
  3. AGC (RMS 包络跟踪 + 噪声门限 + 软限幅)：拉齐远近音量并防止削波与底噪放大。
  4. 顺序对比实验：验证为何必须按 AEC -> NS -> AGC 而非 NS -> AGC -> AEC 处理。
"""

from pathlib import Path
import wave

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# 1. Audio I/O & Metrics
# ---------------------------------------------------------------------------

def save_wav(path: Path, signal: np.ndarray, fs: int = 16000) -> None:
    """将 [-1, 1] 浮点信号保存为 16-bit PCM WAV 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(signal, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm16.tobytes())


def rms_db(x: np.ndarray) -> float:
    """计算信号均方根电平 (dBFS)。"""
    return float(20.0 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12))


def snr_db(clean: np.ndarray, processed: np.ndarray) -> float:
    """计算处理后信号相对参考纯净信号的信噪比 (dB)。"""
    sig_pow = float(np.mean(clean ** 2))
    err_pow = float(np.mean((processed - clean) ** 2))
    return float(10.0 * np.log10((sig_pow + 1e-12) / (err_pow + 1e-12)))


def erle_db(before: np.ndarray, after: np.ndarray) -> float:
    """回声返回损耗增强 (ERLE, dB)：衡量回声/残差功率被衰减了多少。"""
    p_before = float(np.mean(before ** 2))
    p_after = float(np.mean(after ** 2))
    return float(10.0 * np.log10((p_before + 1e-12) / (p_after + 1e-12)))


# ---------------------------------------------------------------------------
# 2. Synthetic Test Scene
# ---------------------------------------------------------------------------

def synthesize_speech_like(
    n_samples: int,
    fs: int,
    f0_base: float,
    formants: list[tuple[float, float, float]],
    syllable_hz: float,
    rng: np.random.Generator,
    unvoiced_ratio: float = 0.25,
    env_floor: float = 0.25,
) -> np.ndarray:
    """
    合成宽带、类语音的测试信号：
    - 带音高起伏的谐波序列 + 高斯共振峰包络（模拟浊音元音）
    - 少量高频随机噪声（模拟清音辅音，同时保证远端信号在全频带持续激励，利于 NLMS 收敛）
    - 升余弦音节包络调制（模拟说话停顿与起伏）
    """
    t = np.arange(n_samples) / fs

    # 缓慢起伏的基频相位
    f0_t = f0_base * (1.0 + 0.08 * np.sin(2.0 * np.pi * 1.7 * t))
    phase = 2.0 * np.pi * np.cumsum(f0_t) / fs

    voiced = np.zeros(n_samples, dtype=np.float64)
    nyquist = fs * 0.45
    max_harm = int(nyquist / f0_base)
    for k in range(1, max_harm + 1):
        freq = k * f0_base
        amp = 0.0
        for center, bw, weight in formants:
            amp += weight * np.exp(-0.5 * ((freq - center) / bw) ** 2)
        # 加上微弱高频基底，避免谐波间隙能量完全为零
        amp = amp + 0.08 / (1.0 + freq / 2500.0)
        voiced += amp * np.sin(k * phase + rng.uniform(0.0, 2.0 * np.pi))

    # 轻度宽带辅音成分（差分近似高通），提升远端信号全频带激励性
    voiced /= np.std(voiced) + 1e-12
    if unvoiced_ratio > 0.0:
        raw_noise = rng.standard_normal(n_samples)
        unvoiced = np.diff(raw_noise, prepend=raw_noise[0])
        unvoiced /= np.std(unvoiced) + 1e-12
        raw = (1.0 - unvoiced_ratio) * voiced + unvoiced_ratio * unvoiced
    else:
        raw = voiced

    # 音节包络（保留一定最小底幅，使说话段能量较连续）
    syl_env = env_floor + (1.0 - env_floor) * (0.5 * (1.0 - np.cos(2.0 * np.pi * syllable_hz * t))) ** 1.2
    # 首尾 25ms 淡入淡出，避免截断爆音
    fade_n = min(int(0.025 * fs), n_samples // 10)
    if fade_n > 0:
        syl_env[:fade_n] *= np.linspace(0.0, 1.0, fade_n)
        syl_env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    out = raw * syl_env
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-12)


def build_test_scene(fs: int = 16000) -> dict:
    """
    构造 6.0 秒、4 段互不重叠的 3A 测试场景：
      - noise_only  (0.0s - 0.9s): 仅稳态背景噪声 (RMS ≈ 0.020, -34 dBFS)
      - echo_only   (1.0s - 2.8s): 仅远端播放产生的声学回声 + 噪声 (稳态评估取 1.6s - 2.8s)
      - near_loud   (3.0s - 4.3s): 近端大声说话 (RMS ≈ 0.28, -11 dBFS) + 噪声
      - near_quiet  (4.5s - 5.8s): 近端小声说话 (RMS ≈ 0.055, -25 dBFS) + 噪声
    """
    rng = np.random.default_rng(42)
    duration_s = 6.0
    n_samples = int(duration_s * fs)

    def seg(start_s: float, end_s: float) -> slice:
        return slice(int(start_s * fs), int(end_s * fs))

    segments = {
        "noise_only": seg(0.0, 0.9),
        "echo_only": seg(1.0, 2.8),
        "echo_steady": seg(1.6, 2.8),
        "near_loud": seg(3.0, 4.3),
        "near_quiet": seg(4.5, 5.8),
    }

    # 房间冲激响应 (RIR, 96 taps < AEC filter_len 128)
    rir_len = 96
    rir = np.zeros(rir_len, dtype=np.float64)
    rir[16] = 0.65   # 直达声延迟 (1.0 ms)
    rir[32] = -0.30  # 早期反射 1
    rir[52] = 0.18   # 早期反射 2
    rir[74] = -0.10  # 早期反射 3
    k = np.arange(rir_len)
    tail = 0.04 * np.exp(-k / 20.0) * rng.standard_normal(rir_len)
    tail[:16] = 0.0  # 直达声前满足因果性
    rir += tail
    rir *= 0.75 / (np.linalg.norm(rir) + 1e-12)

    # 远端参考信号 (仅在 echo_only 段播放；较高宽带辅音比例利于 NLMS 全频带辨识)
    far_end = np.zeros(n_samples, dtype=np.float64)
    s_echo = segments["echo_only"]
    far_clip = synthesize_speech_like(
        s_echo.stop - s_echo.start,
        fs=fs,
        f0_base=145.0,
        formants=[(500.0, 140.0, 1.0), (1600.0, 260.0, 0.7), (2800.0, 350.0, 0.4)],
        syllable_hz=2.2,
        rng=rng,
        unvoiced_ratio=0.35,
        env_floor=0.20,
    )
    far_end[s_echo] = 0.22 * far_clip
    # 轻微软限幅，避免谐波峰值因子过高导致输入音频削波
    far_end = np.tanh(far_end / 0.85) * 0.85

    # 声学回声 = 远端参考信号 * RIR
    y_echo = np.convolve(far_end, rir)[:n_samples]

    # 近端纯净语音 (大声段 + 小声段；以谐波浊音为主)
    near_end = np.zeros(n_samples, dtype=np.float64)
    s_loud = segments["near_loud"]
    loud_clip = synthesize_speech_like(
        s_loud.stop - s_loud.start,
        fs=fs,
        f0_base=210.0,
        formants=[(650.0, 150.0, 1.0), (1900.0, 280.0, 0.75), (3100.0, 380.0, 0.4)],
        syllable_hz=3.0,
        rng=rng,
        unvoiced_ratio=0.04,
    )
    near_end[s_loud] = 0.20 * loud_clip

    s_quiet = segments["near_quiet"]
    quiet_clip = synthesize_speech_like(
        s_quiet.stop - s_quiet.start,
        fs=fs,
        f0_base=210.0,
        formants=[(600.0, 140.0, 1.0), (1750.0, 260.0, 0.75), (2950.0, 360.0, 0.4)],
        syllable_hz=3.0,
        rng=rng,
        unvoiced_ratio=0.04,
    )
    near_end[s_quiet] = 0.042 * quiet_clip

    # 持续稳态背景噪声 (RMS ≈ 0.015, -36.5 dBFS)
    noise = rng.standard_normal(n_samples)
    noise = 0.015 * noise / (np.sqrt(np.mean(noise ** 2)) + 1e-12)

    mic = near_end + y_echo + noise

    return {
        "fs": fs,
        "far_end": far_end,
        "near_end": near_end,
        "y_echo": y_echo,
        "noise": noise,
        "mic": mic,
        "rir": rir,
        "segments": segments,
    }


# ---------------------------------------------------------------------------
# 3. Module 1: AEC — Time-Domain NLMS Adaptive Filter
# ---------------------------------------------------------------------------

def aec_nlms(
    mic: np.ndarray,
    far_end: np.ndarray,
    filter_len: int = 128,
    mu: float = 0.15,
    eps: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    归一化最小均方 (NLMS) 回声消除：
        y_hat[n] = w^T x_vec[n]
        e[n]     = mic[n] - y_hat[n]
        w       += (mu * e[n] / (||x_vec[n]||^2 + eps)) * x_vec[n]

    注：正则化项 eps=0.05 可防止远端音节低谷能量变小时，背景噪声被放大并吹偏滤波器权重。
    当 far_end == 0 时 x_vec 为零向量，权重 w 自动冻结。
    真实场景中若存在近端与远端同时说话（双讲 Double-Talk），还需配合双讲检测 (DTD)
    在双讲期间冻结权重更新，否则近端语音会被当成误差导致滤波器发散。
    """
    n_samples = len(mic)
    w = np.zeros(filter_len, dtype=np.float64)
    y_hat = np.zeros(n_samples, dtype=np.float64)
    err = np.zeros(n_samples, dtype=np.float64)

    # 左侧补 filter_len - 1 个零，方便用切片直接取出 [x[n], x[n-1], ..., x[n-L+1]]
    x_pad = np.concatenate([np.zeros(filter_len - 1, dtype=np.float64), far_end])
    for n in range(n_samples):
        x_vec = x_pad[n : n + filter_len][::-1]
        y_hat[n] = np.dot(w, x_vec)
        e_n = mic[n] - y_hat[n]
        err[n] = e_n
        norm = np.dot(x_vec, x_vec) + eps
        w += (mu * e_n / norm) * x_vec

    return err, y_hat, w


# ---------------------------------------------------------------------------
# 4. Module 2: NS — STFT + Decision-Directed Wiener Filter
# ---------------------------------------------------------------------------

def _sqrt_hann(n_fft: int) -> np.ndarray:
    """周期平方根 Hann 窗，hop = n_fft // 2 时满足 WOLA 常数叠加 (sum(w^2) == 1)。"""
    return np.sqrt(np.hanning(n_fft + 1)[:-1])


def stft(x: np.ndarray, n_fft: int = 512, hop: int = 256) -> np.ndarray:
    """纯 NumPy STFT；首尾补窗对齐保证与 istft 配合时达到机器精度重建。"""
    win = _sqrt_hann(n_fft)
    pad = hop
    min_len = len(x) + 2 * pad
    num_frames = 1 + int(np.ceil(max(min_len - n_fft, 0) / hop))
    total_len = (num_frames - 1) * hop + n_fft
    x_pad = np.zeros(total_len, dtype=np.float64)
    x_pad[pad : pad + len(x)] = x

    spec = np.empty((num_frames, n_fft // 2 + 1), dtype=np.complex128)
    for t in range(num_frames):
        start = t * hop
        spec[t] = np.fft.rfft(x_pad[start : start + n_fft] * win)
    return spec


def istft(spec: np.ndarray, orig_len: int, n_fft: int = 512, hop: int = 256) -> np.ndarray:
    """纯 NumPy ISTFT（加窗重叠相加并除以窗能量和）。"""
    win = _sqrt_hann(n_fft)
    num_frames = spec.shape[0]
    total_len = (num_frames - 1) * hop + n_fft
    out = np.zeros(total_len, dtype=np.float64)
    win_sum = np.zeros(total_len, dtype=np.float64)

    for t in range(num_frames):
        start = t * hop
        frame = np.fft.irfft(spec[t], n=n_fft)
        out[start : start + n_fft] += frame * win
        win_sum[start : start + n_fft] += win ** 2

    mask = win_sum > 1e-8
    out[mask] /= win_sum[mask]
    pad = hop
    return out[pad : pad + orig_len]


def ns_wiener(
    x: np.ndarray,
    fs: int = 16000,
    n_fft: int = 512,
    hop: int = 256,
    noise_init_s: float = 0.6,
    alpha: float = 0.95,
    gain_floor: float = 0.1,
) -> np.ndarray:
    """
    频域维纳滤波降噪（Ephraim-Malah Decision-Directed 先验 SNR 估计）：
      - 简化假设：利用开头 `noise_init_s` 秒的纯噪声段初始化稳态噪声功率谱 noise_psd。
        （工程上通常会配合噪声跟踪算法如 MCRA / 最小值跟踪以适应非稳态噪声。）
      - 后验 SNR: gamma = |Y|^2 / noise_psd
      - 先验 SNR: xi    = alpha * (|S_hat_prev|^2 / noise_psd) + (1 - alpha) * max(gamma - 1, 0)
      - 维纳增益: G     = max(xi / (xi + 1), gain_floor)
    """
    spec = stft(x, n_fft=n_fft, hop=hop)
    mag_sq = np.abs(spec) ** 2

    noise_frames = max(1, int(round(noise_init_s * fs / hop)))
    noise_frames = min(noise_frames, spec.shape[0])
    noise_psd = np.mean(mag_sq[:noise_frames], axis=0) + 1e-12

    enhanced_spec = np.empty_like(spec)
    prev_clean_sq = np.zeros(spec.shape[1], dtype=np.float64)

    for t in range(spec.shape[0]):
        gamma = mag_sq[t] / noise_psd
        if t == 0:
            xi = np.maximum(gamma - 1.0, 0.0)
        else:
            xi = alpha * (prev_clean_sq / noise_psd) + (1.0 - alpha) * np.maximum(gamma - 1.0, 0.0)
        gain = np.maximum(xi / (xi + 1.0), gain_floor)
        enhanced_spec[t] = gain * spec[t]
        prev_clean_sq = np.abs(enhanced_spec[t]) ** 2

    return istft(enhanced_spec, len(x), n_fft=n_fft, hop=hop)


# ---------------------------------------------------------------------------
# 5. Module 3: AGC — RMS Envelope Follower + Noise Gate + Soft Limiter
# ---------------------------------------------------------------------------

def agc_compressor(
    x: np.ndarray,
    fs: int = 16000,
    target_rms: float = 0.12,
    noise_gate: float = 0.008,
    min_gain: float = 0.25,
    max_gain: float = 6.0,
    attack_s: float = 0.01,
    release_s: float = 0.06,
    gain_attack_s: float = 0.01,
    gain_release_s: float = 0.06,
    soft_thresh: float = 0.80,
    ceiling: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """
    自动增益控制 (AGC)：
      1. RMS 包络跟踪（非对称 Attack/Release 平滑能量）。
      2. 噪声门限：当包络 RMS < noise_gate 时保持增益 1.0，避免把静音段底噪放大（呼吸效应）。
      3. 增益平滑：限制增益突变速率，避免咔哒声与拉链噪声。
      4. C^1 光滑软限幅：超过 soft_thresh 的瞬态峰值用 tanh 平滑压制在 ceiling 以内。
    """
    a_att = np.exp(-1.0 / (attack_s * fs))
    a_rel = np.exp(-1.0 / (release_s * fs))
    g_att = np.exp(-1.0 / (gain_attack_s * fs))
    g_rel = np.exp(-1.0 / (gain_release_s * fs))

    headroom = ceiling - soft_thresh
    y = np.empty_like(x, dtype=np.float64)
    gains = np.empty_like(x, dtype=np.float64)

    env_sq = 0.0
    smooth_gain = 1.0

    for n, sample in enumerate(x):
        s_sq = sample * sample
        alpha = a_att if s_sq > env_sq else a_rel
        env_sq = alpha * env_sq + (1.0 - alpha) * s_sq
        rms = np.sqrt(env_sq + 1e-12)

        if rms < noise_gate:
            desired_gain = 1.0
        else:
            desired_gain = float(np.clip(target_rms / rms, min_gain, max_gain))

        g_alpha = g_att if desired_gain < smooth_gain else g_rel
        smooth_gain = g_alpha * smooth_gain + (1.0 - g_alpha) * desired_gain
        gains[n] = smooth_gain

        u = sample * smooth_gain
        au = abs(u)
        if au <= soft_thresh:
            y[n] = u
        else:
            limited = soft_thresh + headroom * np.tanh((au - soft_thresh) / headroom)
            y[n] = limited if u >= 0.0 else -limited

    return y, gains


# ---------------------------------------------------------------------------
# 6. Visualization
# ---------------------------------------------------------------------------

def plot_comparison(
    stages: list[tuple[str, np.ndarray]],
    fs: int,
    segments: dict[str, slice],
    out_path: Path,
) -> None:
    """绘制 4×2 对比图：左列时域波形，右列对数幅度 STFT 语谱图。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = len(stages[0][1])
    t = np.arange(n_samples) / fs

    boundaries_s = [0.9, 1.0, 2.8, 3.0, 4.3, 4.5, 5.8]
    label_regions = [
        ("Noise", segments["noise_only"]),
        ("Echo", segments["echo_only"]),
        ("Near (Loud)", segments["near_loud"]),
        ("Near (Quiet)", segments["near_quiet"]),
    ]

    fig, axes = plt.subplots(len(stages), 2, figsize=(13, 9.8), sharex=True)
    fig.suptitle("3A Speech Front-End Comparison: AEC -> NS -> AGC", fontsize=14, y=0.975)

    spec_img = None
    for row, (title, sig) in enumerate(stages):
        ax_w, ax_s = axes[row, 0], axes[row, 1]

        # 左列：波形
        ax_w.plot(t, sig, linewidth=0.45, color="#1f6aa5")
        ax_w.set_ylim(-1.05, 1.05)
        ax_w.set_ylabel("Amplitude", fontsize=9)
        ax_w.set_title(f"{title} — Waveform", fontsize=10, loc="left")
        ax_w.grid(alpha=0.25, linewidth=0.5)

        # 右列：STFT 语谱图 (dB)
        spec = stft(sig, n_fft=512, hop=256)
        spec_db = 20.0 * np.log10(np.abs(spec).T + 1e-6)
        extent = [0.0, n_samples / fs, 0.0, fs / 2000.0]
        spec_img = ax_s.imshow(
            spec_db,
            origin="lower",
            aspect="auto",
            extent=extent,
            vmin=-80.0,
            vmax=20.0,
            cmap="magma",
        )
        ax_s.set_ylabel("Freq (kHz)", fontsize=9)
        ax_s.set_title(f"{title} — Spectrogram (dB)", fontsize=10, loc="left")

        # 竖虚线标注各段边界
        for b in boundaries_s:
            ax_w.axvline(b, color="#555555", linestyle="--", linewidth=0.6, alpha=0.6)
            ax_s.axvline(b, color="#dddddd", linestyle="--", linewidth=0.6, alpha=0.55)

        # 仅在第一行子图标题上方标注分段名称，避免与标题重叠
        if row == 0:
            for lbl, sl in label_regions:
                mid = 0.5 * (sl.start + sl.stop) / fs
                ax_w.text(
                    mid,
                    1.20,
                    lbl,
                    transform=ax_w.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#222222",
                )
                ax_s.text(
                    mid,
                    1.20,
                    lbl,
                    transform=ax_s.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#222222",
                )

    axes[-1, 0].set_xlabel("Time (s)", fontsize=10)
    axes[-1, 1].set_xlabel("Time (s)", fontsize=10)

    fig.subplots_adjust(left=0.07, right=0.91, top=0.86, bottom=0.06, hspace=0.42, wspace=0.18)
    cbar_ax = fig.add_axes([0.925, 0.08, 0.015, 0.80])
    fig.colorbar(spec_img, cax=cbar_ax, label="Magnitude (dB)")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Pipeline Runner
# ---------------------------------------------------------------------------

def main() -> None:
    scene = build_test_scene(fs=16000)
    fs = scene["fs"]
    far_end = scene["far_end"]
    near_end = scene["near_end"]
    y_echo = scene["y_echo"]
    mic = scene["mic"]
    rir = scene["rir"]
    seg = scene["segments"]

    # 标准 3A 链路：AEC -> NS -> AGC
    after_aec, y_hat, w = aec_nlms(mic, far_end)
    after_ns = ns_wiener(after_aec, fs=fs)
    after_agc, _ = agc_compressor(after_ns, fs=fs)

    # 错误顺序对比：NS -> AGC -> AEC（非线性/时变处理破坏线性回声路径）
    wrong_ns = ns_wiener(mic, fs=fs)
    wrong_agc, _ = agc_compressor(wrong_ns, fs=fs)
    wrong_aec, _, _ = aec_nlms(wrong_agc, far_end)

    # 保存可试听 WAV 文件
    out_dir = Path(__file__).parent / "output"
    save_wav(out_dir / "0_far_end.wav", far_end, fs)
    save_wav(out_dir / "1_mic_input.wav", mic, fs)
    save_wav(out_dir / "2_after_aec.wav", after_aec, fs)
    save_wav(out_dir / "3_after_ns.wav", after_ns, fs)
    save_wav(out_dir / "4_after_agc.wav", after_agc, fs)
    save_wav(out_dir / "ref_near_end_clean.wav", near_end, fs)

    # 绘制对比图
    stages = [
        ("1. Mic Input", mic),
        ("2. After AEC (NLMS)", after_aec),
        ("3. After NS (Wiener)", after_ns),
        ("4. After AGC (Envelope + Limiter)", after_agc),
    ]
    plot_comparison(stages, fs, seg, out_dir / "comparison.png")

    # 量化指标统计
    s_noise = seg["noise_only"]
    s_echo_ss = seg["echo_steady"]
    s_loud = seg["near_loud"]
    s_quiet = seg["near_quiet"]

    aec_total_erle = erle_db(mic[s_echo_ss], after_aec[s_echo_ss])
    aec_pure_erle = erle_db(y_echo[s_echo_ss], (y_echo - y_hat)[s_echo_ss])
    rir_rel_err = float(np.linalg.norm(w[: len(rir)] - rir) / (np.linalg.norm(rir) + 1e-12)) * 100.0
    correct_echo_res_db = rms_db(after_agc[s_echo_ss])
    wrong_echo_res_db = rms_db(wrong_aec[s_echo_ss])

    ns_noise_atten = erle_db(after_aec[s_noise], after_ns[s_noise])
    loud_snr_before = snr_db(near_end[s_loud], after_aec[s_loud])
    loud_snr_after = snr_db(near_end[s_loud], after_ns[s_loud])
    quiet_snr_before = snr_db(near_end[s_quiet], after_aec[s_quiet])
    quiet_snr_after = snr_db(near_end[s_quiet], after_ns[s_quiet])

    loud_db_before = rms_db(after_ns[s_loud])
    quiet_db_before = rms_db(after_ns[s_quiet])
    gap_before = loud_db_before - quiet_db_before

    loud_db_after = rms_db(after_agc[s_loud])
    quiet_db_after = rms_db(after_agc[s_quiet])
    gap_after = loud_db_after - quiet_db_after

    peak_after = float(np.max(np.abs(after_agc)))
    noise_db_after_agc = rms_db(after_agc[s_noise])

    print("=== 3A Speech Front-End Demo (AEC -> NS -> AGC) ===")
    print(f"Sample Rate: {fs} Hz | Duration: {len(mic) / fs:.1f} s\n")

    print("[1. AEC — NLMS]")
    print(f"  Steady-state Total ERLE (1.6-2.8s) : {aec_total_erle:6.2f} dB")
    print(f"  Pure Echo Cancellation  (1.6-2.8s) : {aec_pure_erle:6.2f} dB")
    print(f"  RIR Identification Rel. Error      : {rir_rel_err:6.2f} %")
    print(f"  End-to-End Residual Echo (1.6-2.8s): "
          f"AEC->NS->AGC {correct_echo_res_db:6.2f} dBFS vs "
          f"NS->AGC->AEC {wrong_echo_res_db:6.2f} dBFS  "
          f"(wrong order {wrong_echo_res_db - correct_echo_res_db:+.2f} dB worse)\n")

    print("[2. NS — STFT Wiener Filter]")
    print(f"  Noise-only Attenuation (0.0-0.9s)  : {ns_noise_atten:6.2f} dB")
    print(f"  Loud Near-end SNR                  : {loud_snr_before:6.2f} dB -> {loud_snr_after:6.2f} dB  "
          f"({loud_snr_after - loud_snr_before:+.2f} dB)")
    print(f"  Quiet Near-end SNR                 : {quiet_snr_before:6.2f} dB -> {quiet_snr_after:6.2f} dB  "
          f"({quiet_snr_after - quiet_snr_before:+.2f} dB)\n")

    print("[3. AGC — RMS Envelope + Noise Gate + Soft Limiter]")
    print(f"  Loud Near-end RMS                  : {loud_db_before:6.2f} dBFS -> {loud_db_after:6.2f} dBFS")
    print(f"  Quiet Near-end RMS                 : {quiet_db_before:6.2f} dBFS -> {quiet_db_after:6.2f} dBFS")
    print(f"  Loud vs Quiet Gap                  : {gap_before:6.2f} dB   -> {gap_after:6.2f} dB")
    print(f"  Output Peak Amplitude              : {peak_after:6.4f} (ceiling 0.95)")
    print(f"  Noise-only RMS after AGC           : {noise_db_after_agc:6.2f} dBFS (noise gate active)\n")

    print(f"Saved WAVs and comparison plot to: {out_dir}")


if __name__ == "__main__":
    main()
