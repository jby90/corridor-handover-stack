# corridor-handover-stack

Source modules, evaluation scripts, precommitted protocol locks, frozen policy checkpoints, and machine-readable episode- and batch-level benchmark datasets for **layered multi-robot narrow-corridor traversal and handover fallback reduction under unknown heterogeneous actuation faults**.

## Overview

This repository implements and evaluates a three-layer closed-loop navigation stack for a five-robot team executing three-stage sequential formation missions through rotating and asymmetric offset narrow corridors in synchronous continuous 2D simulation (VMAS v1.5.2, $\Delta t = 0.1\,\mathrm{s}$) under unknown heterogeneous actuation faults (`dual_mixed`: simultaneous gain attenuation, three-step command-queue delay, Bernoulli previous-force hold, and Gaussian force noise on two unidentified robots out of five) and a strict causal public-information boundary (`private_parameter_reads = 0`):

- **Layer 1 (Upstream Trajectory Optimizer & Corridor-Exit Weight Schedule)**: GPU-parallel sampling-based model predictive control with 8-step projected Adam refinement (`RolloutModel`, $H_u = 12$, $M = 4$ CRN replicas, 4,052 nominal rollouts/step = 3,968 sampling + 52 forward refinement + 32 gradient rollouts), combining anisotropic corridor-funnel shaping, low-estimated-gain propulsion, and a smooth spatial logistic corridor-exit weight schedule (`v3_b_exit_base` in `scripts/run_serial_control.py`).
- **Layer 2 (Handover Planner & Delay-Augmented LQR Tracker)**: Centroid-triggered single-query sequential convex programming (`Bridge`, `CLARABEL` SOCP/SCP at $H_b = 12$ with long-horizon $H_b = 20$ fallback) and per-axis 5D delay-augmented discrete-time LQR tracking (`Tracker`).
- **Layer 3 (Delay-Aware Safety Filter)**: Per-step substep-jump quadratic programming projection (`OSQP`, $H_p = 8$, $8.0\,\mathrm{mm}$ nominal clearance) with two-stage minimax soft-slack restoration (`HiGHS` LP + `OSQP`, `point_proj`).
- **Causal Public-Information Estimator**: Online likelihood-ratio gain/delay interval observer (`PublicSignal` and `AuditedDelegate`) operating on public positions, velocities, geometry, and previously issued commands (using the known $\le 2$-of-$5$ faulty-robot cardinality bound without reading fault identities or ground-truth parameters).

## Repository Structure

```text
corridor-handover-stack/
├── checkpoints/
│   ├── actor_seed22/final_actor.pt       # Frozen nominal policy checkpoint (SHA-256: 6e66f161f7dd9e93...)
│   └── passage_gnn/8e2d2_4899.pt         # Official pretrained Passage-GNN checkpoint (SHA-256: 234c299087c098fa...)
├── data/                                 # Complete machine-readable episode/batch benchmark datasets (17 CSV/JSON files)
│   ├── DATA_DICTIONARY.md                # Column-by-column schema for all 15 CSV + 2 JSON files (145+ columns)
│   ├── dev_24scenes_episode_summary.csv
│   ├── unseen_24scenes_episode_summary.csv
│   ├── unseen_24scenes_14arms_full_benchmark.csv
│   ├── asymmetric_24scenes_5arms_summary.csv
│   ├── asymmetric_20runs_batch_timing_and_solver_summary.csv
│   ├── stage_timing_and_b3_audit_summary.csv
│   ├── interface_and_schedule_sensitivity_summary.csv
│   ├── interface_and_schedule_sensitivity_episodes.csv
│   ├── interface_and_schedule_sensitivity_44runs_batch_timing.csv
│   ├── fig1_panel_b_profiles.csv
│   ├── fig1_panel_c_u0_ep4_snapshots.json
│   ├── fig2_unseen_paired_steps.csv
│   ├── fig3_unseen_handover_phase_portrait.csv
│   ├── fig4_handover_and_stage_timing.csv
│   ├── fig5_baselines_and_ablations.csv
│   ├── fig6_panel_a_a2_ep0_trajectories.json
│   └── fig6_asymmetric_24scenes_paired_summary.csv
├── protocols/                            # Precommitted SHA-256 locks, RELEASE_MANIFEST.json, and LOCK_MAPPING.md
├── research/                             # Core three-layer control, handover, safety projection, and observer modules
├── results/sota_reference_v1/            # Canonical 5-robot formation template library (`cc_mdfp_library.json`)
├── scripts/                              # Suite runners, standalone runtime verifier, and bottom-up dataset verifier
│   ├── release_runtime.py                # Standalone `RELEASE_MANIFEST.json` SHA-256 verifier & path router
│   ├── verify_benchmark_metrics.py       # <1 s bottom-up recomputation of suite/figure CSVs & checkpoint hashes
│   ├── run_serial_control.py             # Layer-1 exit-scheduled cost (`make_raw_cost`) & batch `b0` runner
│   ├── common_eval.py                    # Shared causal worker, solver/clearance auditor, and telemetry helpers
│   ├── run_unseen_holdout.py             # Precommitted 24-scene unseen-seed holdout (`u0`--`u3`) driver
│   ├── run_b3_timing_audit.py            # Counterbalanced 3x3 alternating timing audit on batch `b3`
│   ├── run_14arms_baselines_ablations.py # 14-arm baseline (PD, ERC, Passage-GNN, MPPI) & ablation runner
│   ├── run_asymmetric_corridor_suite.py  # Zero-retuning 24-scene asymmetric offset corridor (`a0`--`a3`) runner
│   └── run_interface_and_schedule_sensitivity.py # 44-run downstream-deferral, 2x2 Bridge factorial & schedule sensitivity runner
├── src/tcfm_mappo/                       # VMAS heterogeneous fault channel, scenario definitions, and external adapters
└── third_party/VMAS/vmas/                # Vendored VMAS v1.5.2 2D simulator (`core.py` SHA-256: 0f85d3800babf65b...)
```

## Quick Dataset, Protocol & Checkpoint Verification (<1 s, No GPU Required)

To verify both frozen checkpoint full 64-character SHA-256 digests and validate all 17 shipped CSV/JSON benchmark files in `data/` against the precommitted protocol JSONs in `protocols/` (where all 10,019 cells across the 10 derived summary, batch-timing, spatial-profile, and figure CSVs are cross-checked, recomputed, or bounded, and primary per-episode observations are key-, seed-, step-order-, and physical-range-validated):

```bash
pip install numpy
python scripts/verify_benchmark_metrics.py
```

*Verification scope*: `verify_benchmark_metrics.py` audits checkpoint SHA-256 digests, ensures all `10,019` cells across the 10 summary, batch-timing, spatial-profile, and figure CSVs are cross-checked, recomputed, or bounded (with outer OS subprocess wall-clock fields bounded relative to `internal_elapsed_s`), and enforces primary-key uniqueness, protocol seed matching, stage-step monotonicity (`1 <= A <= B <= C <= 600`), and physical arena/clearance bounds across the 5 episode CSVs and 2 JSON snapshots without launching GPU rollouts. Reproducing raw per-frame `.npz` trajectories, contact arrays, and solver traces from scratch requires running the closed-loop GPU simulation drivers below.

## Tested Platform & Closed-Loop Simulation Dependencies

All archived closed-loop benchmark suites were executed serially on a single CUDA GPU (`NVIDIA GeForce RTX 4090`, `CUDA_VISIBLE_DEVICES=0`, single CPU thread `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) under Windows 10/11 x64 with Python 3.10/3.11, PyTorch 2.x (CUDA 12.x), VMAS 1.5.2 (vendored under `third_party/VMAS`), BenchMARL 1.5.2, CVXPY 1.4+, Clarabel 0.6+, OSQP 0.6.3+, and SciPy 1.11+ (HiGHS LP). Posix fallbacks are included in `scripts/common_eval.py` for Linux/macOS execution.

```bash
pip install -r requirements.txt
```

Each suite runner writes its run logs, manifests, summaries, and `.npz` traces into its own isolated directory under `outputs/<suite_name>/` (leaving tracked repository files untouched and verifying `protocols/RELEASE_MANIFEST.json` before and after every job):

```bash
# Single-batch worker smoke example (6 episodes x 600 steps of safety-filtered PD on asymmetric batch a0;
# uses distinct `--run-name smoke_a0_pd_point_proj` so it does not collide with full-suite `a0_pd_point_proj`):
python scripts/run_asymmetric_corridor_suite.py --worker --batch a0 --scene-seed 867531501 --fault-seed 967531501 --offset-seed 767531501 --arm-mode pd_point_proj --gpu 0 --run-name smoke_a0_pd_point_proj

# Full suite drivers (write to outputs/b0_serial_control, outputs/unseen_seed_holdout, outputs/b3_timing_audit, outputs/sota_14arms, outputs/asymmetric_corridor, outputs/interface_and_schedule_sensitivity):
python scripts/run_serial_control.py
python scripts/run_unseen_holdout.py
python scripts/run_b3_timing_audit.py
python scripts/run_14arms_baselines_ablations.py
python scripts/run_asymmetric_corridor_suite.py --driver
python scripts/run_interface_and_schedule_sensitivity.py --driver
```

See `data/DATA_DICTIONARY.md` for definitions of all CSV/JSON columns and `protocols/LOCK_MAPPING.md` for the exact mapping between historical archive locks and `protocols/RELEASE_MANIFEST.json`.

## License

Released under the [MIT License](LICENSE).
