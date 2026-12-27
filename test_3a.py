"""自动化定量验证 3A 语音前端 Demo 的核心性质与指标。"""

import numpy as np

from demo_3a import (
    aec_nlms,
    agc_compressor,
    build_test_scene,
    erle_db,
    istft,
    ns_wiener,
    rms_db,
    snr_db,
    stft,
)


def test_stft_istft_reconstruction() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(12345)
    y = istft(stft(x, n_fft=512, hop=256), len(x), n_fft=512, hop=256)
    max_err = float(np.max(np.abs(y - x)))
    assert max_err < 1e-10, f"STFT/ISTFT reconstruction error too large: {max_err:.3e}"
    print(f"[PASS] test_stft_istft_reconstruction (max_err={max_err:.2e})")


def test_aec_convergence() -> None:
    scene = build_test_scene()
    mic_peak = float(np.max(np.abs(scene["mic"])))
    assert mic_peak < 0.95, f"Input mic audio is clipping: peak={mic_peak:.4f}"

    after_aec, y_hat, w = aec_nlms(scene["mic"], scene["far_end"])
    s = scene["segments"]["echo_steady"]
    rir = scene["rir"]

    total_erle = erle_db(scene["mic"][s], after_aec[s])
    pure_erle = erle_db(scene["y_echo"][s], (scene["y_echo"] - y_hat)[s])
    rel_err = float(np.linalg.norm(w[: len(rir)] - rir) / np.linalg.norm(rir))

    assert total_erle > 12.0, f"Total ERLE too low: {total_erle:.2f} dB"
    assert pure_erle > 20.0, f"Pure echo ERLE too low: {pure_erle:.2f} dB"
    assert rel_err < 0.12, f"RIR relative error too high: {rel_err:.4f}"
    print(f"[PASS] test_aec_convergence (mic_peak={mic_peak:.3f}, total_erle={total_erle:.2f} dB, pure_erle={pure_erle:.2f} dB, rir_err={rel_err:.4f})")


def test_ns_noise_suppression() -> None:
    scene = build_test_scene()
    after_aec, _, _ = aec_nlms(scene["mic"], scene["far_end"])
    after_ns = ns_wiener(after_aec, fs=scene["fs"])

    s_noise = scene["segments"]["noise_only"]
    s_quiet = scene["segments"]["near_quiet"]

    noise_atten = erle_db(after_aec[s_noise], after_ns[s_noise])
    quiet_snr_gain = snr_db(scene["near_end"][s_quiet], after_ns[s_quiet]) - snr_db(
        scene["near_end"][s_quiet], after_aec[s_quiet]
    )

    assert noise_atten > 14.0, f"Noise attenuation too low: {noise_atten:.2f} dB"
    assert quiet_snr_gain > 5.0, f"Quiet SNR improvement too low: {quiet_snr_gain:.2f} dB"
    print(f"[PASS] test_ns_noise_suppression (noise_atten={noise_atten:.2f} dB, quiet_snr_gain={quiet_snr_gain:+.2f} dB)")


def test_agc_leveling_and_safety() -> None:
    scene = build_test_scene()
    after_aec, _, _ = aec_nlms(scene["mic"], scene["far_end"])
    after_ns = ns_wiener(after_aec, fs=scene["fs"])
    after_agc, _ = agc_compressor(after_ns, fs=scene["fs"])

    s_noise = scene["segments"]["noise_only"]
    s_loud = scene["segments"]["near_loud"]
    s_quiet = scene["segments"]["near_quiet"]

    gap_before = rms_db(after_ns[s_loud]) - rms_db(after_ns[s_quiet])
    gap_after = rms_db(after_agc[s_loud]) - rms_db(after_agc[s_quiet])
    peak = float(np.max(np.abs(after_agc)))
    noise_after = rms_db(after_agc[s_noise])

    assert gap_before > 12.0, f"Input loud/quiet gap smaller than expected: {gap_before:.2f} dB"
    assert gap_after < 3.0, f"Output loud/quiet gap too large: {gap_after:.2f} dB"
    assert peak < 0.95, f"Peak exceeded ceiling: {peak:.4f}"
    assert noise_after < -35.0, f"Noise gate failed (pumping): {noise_after:.2f} dBFS"
    print(f"[PASS] test_agc_leveling_and_safety (gap={gap_before:.2f}->{gap_after:.2f} dB, peak={peak:.4f}, noise={noise_after:.2f} dBFS)")


def test_pipeline_order_matters() -> None:
    scene = build_test_scene()
    mic, far_end, fs = scene["mic"], scene["far_end"], scene["fs"]
    s = scene["segments"]["echo_steady"]

    # 正确顺序：AEC -> NS -> AGC
    after_aec, _, _ = aec_nlms(mic, far_end)
    after_ns = ns_wiener(after_aec, fs=fs)
    after_agc, _ = agc_compressor(after_ns, fs=fs)

    # 错误顺序：NS -> AGC -> AEC
    wrong_ns = ns_wiener(mic, fs=fs)
    wrong_agc, _ = agc_compressor(wrong_ns, fs=fs)
    wrong_aec, _, _ = aec_nlms(wrong_agc, far_end)

    correct_res = rms_db(after_agc[s])
    wrong_res = rms_db(wrong_aec[s])
    diff = wrong_res - correct_res
    assert diff >= 10.0, f"Expected wrong order to leave >=10 dB more residual echo, got {diff:.2f} dB"
    print(f"[PASS] test_pipeline_order_matters (correct={correct_res:.2f} dBFS vs wrong={wrong_res:.2f} dBFS, wrong {diff:+.2f} dB worse)")


def main() -> None:
    test_stft_istft_reconstruction()
    test_aec_convergence()
    test_ns_noise_suppression()
    test_agc_leveling_and_safety()
    test_pipeline_order_matters()
    print("\nAll 5 checks passed!")


if __name__ == "__main__":
    main()
