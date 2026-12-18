"""Fixed full-cohort comparison of ordinary stronger predictive references."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from dataclasses import replace, asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from vmas.simulator.core import World

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(HERE.parent / "joint_queue_reference_v1"),
               str(HERE.parent / "continuation_preflight_v1")]
from run_reference import QueueScenario, run_pilot, execution, digest, check_pairing
from tcfm_mappo.joint_queue_projection import JointQueueConfig
from tcfm_mappo.joint_queue_fastpath import fast_project_joint_queue_command
from native_contact_monitor import NativeContactMonitor
from research.substep_jump_reference_v1.projection import project_substep_jump
from research.joint_queue_necessity_v1.run import ActorOnlyPolicy
from research.joint_policy_continuation_v1.diagnostic_copy import thin_diagnostic_fork
from research.native_substep_contact_v1.physics import ContactRecorder


class FullScenario(QueueScenario):
    def make_world(self, *args, **kwargs):
        world = super().make_world(*args, **kwargs)
        self.joint_adapter.config = replace(JointQueueConfig(), command_trust=2.)
        return world


def save_substeps(folder, monitor):
    path = next(folder.glob("task_preserving*.npz"))
    with np.load(path) as d:
        n, horizon = d["contact"].shape
        count = n * horizon
        positions = d["positions"].copy()
        center, direction, width = [d[k].copy() for k in ("corridor_center_trace", "corridor_direction_trace", "corridor_width")]
        endpoint = d["contact"].copy()
        done = d["complete"].any(1)
        steps = np.where(done, d["complete"].argmax(1) + 1, horizon)
        initial = d["initial_contacts"].copy()
    assert np.array_equal(monitor.positions[:, :, 0], positions[:, :-1])
    native_endpoint = NativeContactMonitor(count, device="cuda").count(positions[:, 1:].reshape(count, 5, 2),
        center.reshape(count, 2), direction.reshape(count, 2), width.reshape(count)).cpu().numpy().reshape(n, horizon)
    assert np.array_equal(native_endpoint, endpoint)
    sub = NativeContactMonitor(count * 3, device="cuda").count(monitor.positions.reshape(count * 3, 5, 2),
        np.repeat(center[:, :, None], 3, 2).reshape(count * 3, 2),
        np.repeat(direction[:, :, None], 3, 2).reshape(count * 3, 2),
        np.repeat(width[:, :, None], 3, 2).reshape(count * 3)).cpu().numpy().reshape(n, horizon, 3)
    active = np.arange(horizon)[None] < steps[:, None]
    union = ((sub > 0).any(-1) | (endpoint > 0)) & active
    force = (monitor.magnitudes > 1e-6).any((2, 3)) & active
    np.savez_compressed(folder / "native_substeps.npz", positions=monitor.positions, contact=sub,
                        endpoint=endpoint, force_magnitude=monitor.magnitudes, active=active)
    return dict(substep_union_frames=int(union.sum()), substep_union_contact_episodes=int(union.any(1).sum()),
                substep_union_safe_success=int((done & ~union.any(1) & (initial == 0)).sum()),
                force_active_frames=int(force.sum()), native_endpoint_counts_exact=True)


def main():
    primary = run_pilot.read(ROOT / "results/c3mr_contact_mitigation_final_protocol_v1/protocol.json")
    run_pilot.verify_protocol(primary)
    old = run_pilot.read(HERE.parent / "joint_queue_reference_v1/prospective/results.json")
    baseline = [r for r in old["records"] if r["method"] == "frozen_DASR_plus_joint_queue"]
    out = HERE / "runs"
    out.mkdir(exist_ok=False)
    files = list(HERE.glob("*.py")) + [HERE / "PROTOCOL.md", HERE.parent / "native_substep_contact_v1/physics.py"]
    prior_lock = run_pilot.read(HERE.parent / "joint_queue_necessity_v1/runs/source_lock.json")
    for k, v in prior_lock.items():
        assert digest(ROOT / k) == v, k
    files += [ROOT / k for k in prior_lock]
    run_pilot.write(out / "source_lock.json", {str(p.relative_to(ROOT)): digest(p) for p in files})
    run_pilot.write(out / "runtime_config.json", asdict(replace(JointQueueConfig(), command_trust=2.)))
    gains = run_pilot.read(ROOT / "results/stronger_controls_test_v1/protocol.json")["frozen_selection"]["selected"]["gains"]
    recovery = replace(run_pilot.RECOVERY, position_gain=float(gains[0]), slot_gain=float(gains[1]), damping=float(gains[2]))
    saved = (run_pilot.DelayTubeSafetyScenario, execution.project_joint_queue_command,
             run_pilot.pilot.vmas.make_env, run_pilot.instance.branch_rollout_by_code,
             run_pilot.commitment.fork_env, run_pilot.ResidualPolicyAction, World.step)
    captured, policies, monitor_slot = [], [], [None]
    use_dasr = False

    def root_step(world):
        monitor = monitor_slot[0]
        if monitor is not None and world is monitor.world:
            monitor.frame += 1
            monitor.substep = -1
        return saved[6](world)

    def maker(*args, **kwargs):
        env = saved[2](*args, **kwargs)
        if isinstance(env.scenario, FullScenario):
            captured.append(env)
            assert monitor_slot[0] is None
            monitor = ContactRecorder(env.scenario.world, 600)
            monitor.frame = -1
            monitor.__enter__()
            monitor_slot[0] = monitor
        return env

    def eligible(policy, env, codes, mask, *args, **kwargs):
        env.scenario.joint_adapter.episodes = mask.nonzero().flatten().tolist()
        return saved[3](policy, env, codes, mask, *args, **kwargs)

    def actor_factory(*args):
        policy = saved[5](*args) if use_dasr else ActorOnlyPolicy(*args)
        policies.append(policy)
        return policy

    run_pilot.DelayTubeSafetyScenario = FullScenario
    run_pilot.pilot.vmas.make_env = maker
    run_pilot.instance.branch_rollout_by_code = eligible
    run_pilot.commitment.fork_env = thin_diagnostic_fork
    run_pilot.ResidualPolicyAction = actor_factory
    World.step = root_step
    torch.set_num_threads(1)
    records = []
    try:
        for prior in baseline:
            for method in ("endpoint_full_noDASR", "substep_jump_full_noDASR", "substep_jump_full_DASR"):
                use_dasr = method.endswith("_DASR")
                execution.project_joint_queue_command = fast_project_joint_queue_command if method.startswith("endpoint") else project_substep_jump
                folder = out / prior["actor"] / method
                folder.parent.mkdir(exist_ok=True)
                captured.clear()
                spec = dict(actor=prior["actor"], scene_seed=8421004, fault_seed=9421004,
                            episodes=48, horizon=600, gate={"horizon": 8},
                            planner={"maximum_rounds": 6, "soft_wall_seconds": 20.})
                begin = time.perf_counter()
                summary = run_pilot.run("frozen_dasr", spec, primary, recovery, folder)
                assert len(captured) == 1
                monitor = monitor_slot[0]
                assert monitor.frame == 599 and monitor.substep == 2
                extra = save_substeps(folder, monitor)
                monitor.__exit__()
                monitor_slot[0] = None
                sc = captured[0].scenario
                root_calls = len(policies[-1].traces[id(sc)]) if use_dasr else policies[-1].calls
                assert root_calls == 600
                adapter = sc.joint_adapter
                assert adapter.episodes is None and adapter.record and len(adapter.trace) == 600 * 48
                arrays = {k: np.stack([v[k] for v in adapter.command_rows], 1) for k in ("before", "after")}
                with np.load(folder / "execution.npz") as d:
                    assert np.array_equal(arrays["after"], d["intended"])
                np.savez_compressed(folder / "joint_command_trace.npz", **arrays)
                run_pilot.write(folder / "joint_projection.json", adapter.trace)
                check_pairing(ROOT / prior["folder"], folder)
                record = dict(actor=prior["actor"], method=method, folder=str(folder.relative_to(ROOT)),
                    paired_historical_folder=prior["folder"], summary=summary, substeps=extra,
                    root_policy_calls=root_calls, seconds_including_load_and_native_audit=time.perf_counter() - begin)
                records.append(record)
                run_pilot.write(out / "partial.json", dict(complete=False, records=records))
                print(json.dumps(dict(actor=prior["actor"], method=method, completed=summary["completed"],
                    endpoint_frames=summary["contact_frames"], **extra, mean_steps=summary["mean_steps"])), flush=True)
        assert len(records) == 9
        run_pilot.write(out / "results.json", dict(complete=True, records=records, new_full_rollouts=432,
            unique_reused_scenes=48, actor_conditions=3, fresh_confirmatory=False,
            no_extra_force_telemetry=True, parameters_still_point_estimates=True,
            safe_backup_implemented=False, theory_novelty=False, objective_achieved=False))
    finally:
        if monitor_slot[0] is not None:
            monitor_slot[0].__exit__()
        (run_pilot.DelayTubeSafetyScenario, execution.project_joint_queue_command,
         run_pilot.pilot.vmas.make_env, run_pilot.instance.branch_rollout_by_code,
         run_pilot.commitment.fork_env, run_pilot.ResidualPolicyAction, World.step) = saved


if __name__ == "__main__":
    main()
