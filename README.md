# corridor-handover-stack

Source modules, evaluation scripts, precommitted protocol locks, frozen policy checkpoints, and machine-readable episode-level benchmark datasets for **layered multi-robot narrow-corridor traversal and handover fallback reduction under unknown heterogeneous actuation faults**.

## Overview

This repository implements and evaluates a three-layer closed-loop navigation stack for a five-robot team executing three-stage sequential formation missions through rotating and asymmetric offset narrow corridors in continuous 2D simulation (VMAS v1.5.2) under unknown heterogeneous actuation faults (`dual_mixed`: simultaneous gain attenuation, three-step command-queue delay, Bernoulli previous-force hold, and Gaussian force noise on an unidentified subset of robots) and a strict causal public-information boundary (`private_parameter_reads = 0`):

- **Layer 1 (Upstream Trajectory Optimizer & Corridor-Exit Weight Schedule)**: GPU-parallel sampling-based model predictive control with 8-step projected Adam refinement (`RolloutModel`, $H_u = 12$, $M = 4$ CRN replicas, 4,052 nominal rollouts/step), combining anisotropic corridor-funnel shaping, low-estimated-gain propulsion, and a smooth spatial logistic corridor-exit weight schedule (`v3_b_exit_base` in `scripts/run_serial_control.py`).
- **Layer 2 (Handover Planner & Delay-Augmented LQR Tracker)**: Centroid-triggered single-query sequential convex programming (`Bridge`, `CLARABEL` SOCP/SCP at $H_b = 12$ with long-horizon $H_b = 20$ fallback) and per-axis 5D delay-augmented discrete-time LQR tracking (`Tracker`).
- **Layer 3 (Delay-Aware Safety Filter)**: Per-step substep-jump quadratic programming projection (`OSQP`, $H_p = 8$, $8.0\,\mathrm{mm}$ nominal clearance) with two-stage minimax soft-slack restoration (`HiGHS` LP + `OSQP`, `point_proj`).
- **Causal Public-Information Estimator**: Online likelihood-ratio gain/delay interval observer (`PublicSignal` and `AuditedDelegate`) operating strictly on public positions, velocities, geometry, and previously issued commands.

## Repository Structure

```text
corridor-handover-stack/
├── checkpoints/
│   ├── actor_seed22/final_actor.pt       # Frozen nominal policy checkpoint (SHA-256: 6e66f161f7dd9e93...)
│   └── passage_gnn/8e2d2_4899.pt         # Official pretrained Passage-GNN checkpoint (SHA-256: 234c299087c098fa...)
├── data/                                 # Complete machine-readable episode/batch benchmark datasets (CSV & JSON)
│   ├── DATA_DICTIONARY.md                # Column-by-column schema for all 16 CSV/JSON files
│   ├── dev_24scenes_episode_summary.csv
│   ├── unseen_24scenes_episode_summary.csv
│   ├── unseen_24scenes_14arms_full_benchmark.csv
│   ├── asymmetric_24scenes_5arms_summary.csv
│   ├── asymmetric_20runs_batch_timing_and_solver_summary.csv
│   ├── stage_timing_and_b3_audit_summary.csv
│   ├── fig1_panel_b_profiles.csv
│   ├── fig1_panel_c_u0_ep4_snapshots.json
│   ├── fig2_unseen_paired_steps.csv
│   ├── fig3_unseen_handover_phase_portrait.csv
│   ├── fig4_handover_and_stage_timing.csv
│   ├── fig5_baselines_and_ablations.csv
│   ├── fig6_panel_a_a2_ep0_trajectories.json
│   ├── fig6_asymmetric_24scenes_paired_summary.csv
│   ├── interface_and_schedule_sensitivity_summary.csv
│   └── interface_and_schedule_sensitivity_episodes.csv
├── protocols/                            # Precommitted SHA-256 input locks, seed schedules, and suite summaries
├── research/                             # Core three-layer control, handover, safety projection, and observer modules
├── scripts/                              # Suite runners, audited evaluators, and standalone metric verifier
│   ├── verify_benchmark_metrics.py       # Standalone <1 s verification of all CSV/JSON benchmark statistics
│   ├── run_serial_control.py             # Layer-1 exit-scheduled cost (`make_raw_cost`) & serial batch runner
│   ├── common_eval.py                    # Shared causal worker, solver/clearance auditor, and telemetry helpers
│   ├── run_unseen_holdout.py             # Precommitted 24-scene unseen-seed holdout (`u0`--`u3`) driver
│   ├── run_b3_timing_audit.py            # Counterbalanced 3x3 alternating timing audit on batch `b3`
│   ├── run_14arms_baselines_ablations.py # 14-arm baseline (PD, ERC, Passage-GNN, MPPI) & ablation runner
│   ├── run_asymmetric_corridor_suite.py  # Zero-retuning 24-scene asymmetric offset corridor (`a0`--`a3`) runner
│   └── run_interface_and_schedule_sensitivity.py # 44-run downstream-deferral, 2x2 Bridge factorial & schedule sensitivity runner
└── src/tcfm_mappo/                       # VMAS heterogeneous fault channel, scenario definitions, and external adapters
```

## Quick Verification of Benchmark Datasets

You can verify both checkpoint SHA-256 digests and all episode-level/suite-level benchmark statistics directly from `data/` in under one second (requires only Python 3.10+ and `numpy`):

```bash
pip install numpy
python scripts/verify_benchmark_metrics.py
```

## Simulation Environment Dependencies

Running full closed-loop GPU rollouts via the suite drivers in `scripts/` requires Python 3.10+, a CUDA-capable GPU, VMAS v1.5.2, and the convex optimization solvers listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

See `data/DATA_DICTIONARY.md` for complete definitions of all episode, handover, clearance, solver-iteration, and stage-timing columns, and `protocols/` for the precommitted random seeds and counterbalanced execution schedules.

## License

Released under the [MIT License](LICENSE).
