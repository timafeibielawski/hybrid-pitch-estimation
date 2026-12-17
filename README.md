# Frame-budget-aware hybrid pitch estimation

Code, tests and results of the bachelor's thesis *Latency, Accuracy, and Compute Trade-Offs in Monophonic Pitch Estimation: A Frame-Budget-Aware Hybrid Architecture for Real-Time Audio Input* (IU International University of Applied Sciences, 2026).

The hybrid runs the McLeod Pitch Method (MPM) on every hop and lets the compact neural estimator SwiftF0 verify it asynchronously. The repository contains the offline benchmark, the statistical analysis, the arbitration studies, the compute-budget simulation and the Rust/Godot engine prototype.

## Contents

| Folder | What is in it |
|---|---|
| `python_bench/` | Benchmark runner `thesis_recheck.py` and its unit tests `test_thesis_recheck.py`; one analysis script per phase (`phase4_*` to `phase7_*`); `replay_engine.py` (deterministic replay of the arbitration rules); corpus audit `audit_guitarset_selection.py` with the selected recordings in `phase2_guitarset_selection_audit.csv` |
| `python_bench/results/` | One folder per phase, each with its report (`*_results.md`) and result tables |
| `python_bench/legacy/` | Early prototype scripts, kept for reference; superseded by `thesis_recheck.py` |
| `rust/hybrid_pitch_gdext/` | Rust GDExtension: lock-free audio thread, ONNX inference worker, arbitration and budget governor |
| `godot/` | Godot 4.4 project that loads the extension (`phase7.tscn`); `models/swiftf0.onnx` is the SwiftF0 model |

## Where the numbers in the thesis come from

| Phase | Report | Thesis chapter |
|---|---|---|
| 4 Benchmark and statistics | `results/results_recheck_guitarset_full15/phase4_primary_results.md` | 4 |
| 4b Timing repeats | `results/results_phase4b_timing_repeats/phase4b_timing_results.md` | 4 |
| 4c Performer check | `results/results_phase4c_performer_check/phase4c_performer_summary.csv` | 3.5, 7.3 |
| 5a Guard diagnosis | `results/results_phase5a_diagnosis/phase5a_diagnosis_results.md` | 5 |
| 5b Deterministic replay | `results/results_phase5b_deterministic_replay/phase5b_replay_results.md` | 5 |
| 5c Leave-one-performer-out | `results/results_phase5c_lopo/phase5c_lopo_results.md` | 5 |
| 6 Compute-budget simulation | `results/results_phase6_governor_sim/phase6_governor_results.md` | 6 |
| 7 Rust/Godot engine run | `results/results_phase7_engine/phase7_engine_results.md` | 6 |

Two zip files are attached to the release [v1.0](https://github.com/timafeibielawski/hybrid-pitch-estimation/releases/tag/v1.0) because of their size:

| File | Contents |
|---|---|
| `full15_timing_traces.zip` (150 MB) | The 30 per-frame timing traces of the main benchmark (`*_timing_dsp.csv`, `*_timing_swiftf0.csv`, 580 MB unpacked). Phase 4 and the phase 4b, 5a, 5b and 5c scripts read them. |
| `pilot_results.zip` (76 MB) | The pilot runs on synthetic signals and on the first GuitarSet recordings (Section 3.2 of the thesis). |

Unzip both in the repository root; the files land in their result folders. Running the benchmark recreates the traces as well. `results/replay_cache/` is built by `replay_engine.py` on first use.

## Running it

Python 3 on Windows; the exact package versions are in `python_bench/requirements.txt`. Commands run from `python_bench/`.

```powershell
python -m pip install -r requirements.txt
python -m unittest test_thesis_recheck          # fast correctness tests
python download_guitarset.py                    # GuitarSet into ..\data\guitarset
python thesis_recheck.py --mode synthetic --quick
python thesis_recheck.py --mode guitarset --data-home ..\data\guitarset --output-dir results\results_recheck_guitarset_full15 --track-ids <the 15 IDs in phase2_guitarset_selection_audit.csv>
python phase4_statistics.py
```

The later phases follow the same pattern (`phase4b_timing.py`, `phase5a_diagnosis.py`, `phase5b_replay.py`, `phase5c_lopo.py`, `phase6_governor_sim.py`, then `phase7_export.py`, `phase7_run.py`, `phase7_analysis.py`).

Engine prototype: build the extension with `cargo build --release` in `rust/hybrid_pitch_gdext/` (`rust/` and `godot/` must stay side by side), then run `phase7_run.py` with the environment variable `GODOT_EXE` pointing to the Godot 4.4 console binary.

## Third-party data and models

- **GuitarSet** (Xi et al., 2018), CC BY 4.0, downloaded with `mirdata`. `godot/phase7_data/clip_f32.raw` is an excerpt of one GuitarSet recording.
- **SwiftF0** (Nieradzik, 2025), MIT licence (`godot/models/LICENSE-swift-f0`).

## Licence

The code and results of this repository are released under the MIT licence (`LICENSE`). The third-party data and models above keep their own licences.
