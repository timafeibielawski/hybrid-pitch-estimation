"""Fast correctness checks for thesis_recheck.py; needs numpy/scipy/mir_eval only."""
import unittest
import numpy as np

import thesis_recheck as tr


class ThesisRecheckTests(unittest.TestCase):
    def test_perfect_pitch_metrics(self):
        times = np.arange(0.0, 1.0, 0.01)
        ref = np.full_like(times, 110.0)
        ref[:20] = 0.0
        result = tr.evaluate_pitch(times, ref, times, ref)
        self.assertAlmostEqual(result["RPA"], 1.0, places=6)
        self.assertAlmostEqual(result["RCA"], 1.0, places=6)
        self.assertAlmostEqual(result["VoicingRecall"], 1.0, places=6)
        self.assertAlmostEqual(result["VoicingFalseAlarm"], 0.0, places=6)
        self.assertAlmostEqual(result["GPE20_joint_voiced"], 0.0, places=6)

    def test_octave_error_is_not_chroma_error(self):
        times = np.arange(0.0, 1.0, 0.01)
        ref = np.full_like(times, 110.0)
        est = ref.copy()
        est[30:50] *= 2.0
        result = tr.evaluate_pitch(times, ref, times, est)
        self.assertLess(result["RPA"], 1.0)
        self.assertAlmostEqual(result["RCA"], 1.0, places=6)
        self.assertGreater(result["GPE20_joint_voiced"], 0.0)
        self.assertGreater(result["OctErr_1or2_oct_joint_voiced"], 0.0)

    def test_gpe_is_relative_20_percent_not_50_cents(self):
        times = np.arange(0.0, 1.0, 0.01)
        ref = np.full_like(times, 110.0)
        est = ref.copy()
        est[30:50] *= 1.25
        result = tr.evaluate_pitch(times, ref, times, est)
        self.assertAlmostEqual(result["GPE20_joint_voiced"], 0.20, places=6)

    def test_1024_and_2048_low_e2_lag_limits(self):
        low_e = 82.41
        x_1024 = np.sin(2 * np.pi * low_e * np.arange(1024) / tr.SR)
        x_2048 = np.sin(2 * np.pi * low_e * np.arange(2048) / tr.SR)
        f_1024, _ = tr.mpm_frame(x_1024)
        f_2048, _ = tr.mpm_frame(x_2048)
        self.assertEqual(f_1024, 0.0)
        self.assertAlmostEqual(f_2048, low_e, delta=0.1)
        self.assertGreater(tr.SR / 512, low_e)

    def test_awgn_snr_is_reproducible(self):
        rng = np.random.default_rng(2)
        source = rng.normal(0, 0.15, size=44100).astype(np.float32)
        noisy_a, snr_a = tr.awgn(source, 10.0, seed=123)
        noisy_b, snr_b = tr.awgn(source, 10.0, seed=123)
        self.assertTrue(np.array_equal(noisy_a, noisy_b))
        self.assertAlmostEqual(snr_a, 10.0, delta=0.1)
        self.assertAlmostEqual(snr_b, 10.0, delta=0.1)
        self.assertLessEqual(tr.peak(noisy_a), 0.990001)

    def test_synthetic_reference_follows_attack_bend(self):
        audio, times, f0, onsets = tr.make_synthetic()
        self.assertGreater(f0[0], 82.41)
        self.assertAlmostEqual(f0[-1], 164.81, delta=1.0)
        self.assertEqual(len(onsets), 4)
        self.assertLessEqual(tr.peak(audio), 0.951)

    def test_metrics_use_only_estimate_overlap(self):
        ref_t = np.arange(0.0, 1.0, 0.01)
        ref_f = np.full_like(ref_t, 220.0)
        est_t = np.arange(0.2, 0.8, 0.01)
        est_f = np.full_like(est_t, 220.0)
        result = tr.evaluate_pitch(ref_t, ref_f, est_t, est_f)
        self.assertAlmostEqual(result["EvaluationStartSeconds"], 0.2, delta=0.011)
        self.assertAlmostEqual(result["EvaluationEndSeconds"], 0.8, delta=1e-9)


    def test_swiftf0_minus4_uses_real_frame_timestamp(self):
        class FakeResult:
            def __init__(self, n_samples):
                n_frames = n_samples // 256
                self.timestamps = np.arange(n_frames, dtype=float) * 0.016
                self.pitch_hz = np.full(n_frames, 82.41)
                self.confidence = np.full(n_frames, 0.99)

        class FakeDetector:
            def detect(self, audio, sample_rate, fmin=None, fmax=None):
                return FakeResult(len(audio))

        audio = np.zeros(44100, dtype=np.float32)
        records = tr.run_swiftf0_rolling(FakeDetector(), audio, 128)
        self.assertGreater(len(records), 0)
        # [-4] on an 8-frame 128 ms buffer is at 64 ms; the edge is 128 ms.
        self.assertAlmostEqual(records[0]["frame_age_ms"], 64.0, delta=0.2)
        self.assertAlmostEqual(records[0]["frame_to_result_ms"] - records[0]["frame_age_ms"],
                               records[0]["exec_ms"], delta=0.1)

    def test_hysteresis_counts_distinct_ai_frames_only(self):
        dsp_records = []
        for t in np.arange(0.0, 0.5, tr.HOP / tr.SR):
            dsp_records.append((float(t), float(t + 0.012), 110.0, 0.95, 0.1))
        ai_records = [
            {"frame_time": 0.100, "available_time": 0.180, "frame_to_result_ms": 80.0,
             "f0": 220.0, "confidence": 0.90},
            # Duplicate timestamp must not count as the second estimate.
            {"frame_time": 0.100, "available_time": 0.181, "frame_to_result_ms": 81.0,
             "f0": 220.0, "confidence": 0.90},
            {"frame_time": 0.109, "available_time": 0.189, "frame_to_result_ms": 80.0,
             "f0": 220.0, "confidence": 0.90},
        ]
        output, corrections = tr.hybrid_arbitration(
            dsp_records, ai_records, [0.0], confidence_threshold=0.65,
            use_clarity_fallback=False,
        )
        self.assertEqual(len(corrections), 1)
        self.assertGreater(np.max(output), 110.0)

    def test_stale_ai_result_after_new_onset_is_discarded(self):
        dsp_records = []
        for t in np.arange(0.0, 0.5, tr.HOP / tr.SR):
            dsp_records.append((float(t), float(t + 0.012), 110.0, 0.95, 0.1))
        ai_records = [
            {"frame_time": 0.100, "available_time": 0.220, "frame_to_result_ms": 120.0,
             "f0": 220.0, "confidence": 0.90},
            {"frame_time": 0.109, "available_time": 0.229, "frame_to_result_ms": 120.0,
             "f0": 220.0, "confidence": 0.90},
        ]
        _, corrections = tr.hybrid_arbitration(
            dsp_records, ai_records, [0.0, 0.150], confidence_threshold=0.65,
            use_clarity_fallback=False,
        )
        self.assertEqual(len(corrections), 0)

    def test_spectral_flux_runs_and_returns_sorted_onsets(self):
        audio, _, _, reference_onsets = tr.make_synthetic()
        onsets, _, _ = tr.spectral_flux_onsets(audio)
        self.assertTrue(np.all(np.diff(onsets) > 0))
        self.assertGreater(len(onsets), 0)
        # Synthetic signal is a controlled detector check; real GuitarSet F1 is
        # measured separately and is not assumed to match this perfect result.
        self.assertAlmostEqual(
            tr.onset_match_scores(reference_onsets, onsets)["F1"], 1.0, places=6
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
