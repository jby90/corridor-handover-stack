"""A single prespecified removal, not a new controller or unseen cohort."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "joint_queue_reference_v1"), str(ROOT), str(ROOT / "src")]
from run_reference import QueueScenario, check_pairing, digest, run_pilot
from tcfm_mappo import joint_queue_execution as execution
from tcfm_mappo.joint_queue_fastpath import fast_project_joint_queue_command
from research.joint_policy_continuation_v1.diagnostic_copy import thin_diagnostic_fork
from scripts.diagnose_physical_terminal import policy_action as raw_actor_action


class ActorOnlyPolicy:
    def __init__(self, *args):
        self.calls = 0

    def __call__(self, policy, observations, scenario):
        self.calls += 1
        return raw_actor_action(policy, observations, scenario)


def main():
    primary = run_pilot.read(ROOT / "results/c3mr_contact_mitigation_final_protocol_v1/protocol.json")
    run_pilot.verify_protocol(primary)
    reference = run_pilot.read(HERE.parent / "joint_queue_reference_v1/prospective/results.json")
    for key, value in run_pilot.read(HERE.parent / "joint_queue_reference_v1/prospective/source_lock.json").items():
        assert digest(ROOT / key) == value, key
    out = HERE / "runs"
    out.mkdir(exist_ok=False)
    paths = [Path(__file__), HERE / "PROTOCOL.md", HERE.parent / "joint_queue_reference_v1/run_reference.py",
             HERE.parent / "density_causal_pilot_v1/run_pilot.py",
             HERE.parent / "joint_policy_continuation_v1/diagnostic_copy.py"]
    paths += [ROOT / key for key in run_pilot.read(HERE.parent / "joint_queue_reference_v1/prospective/source_lock.json")]
    run_pilot.write(out / "source_lock.json", {str(p.relative_to(ROOT)): digest(p) for p in paths})
    gains = run_pilot.read(ROOT / "results/stronger_controls_test_v1/protocol.json")["frozen_selection"]["selected"]["gains"]
    recovery = replace(run_pilot.RECOVERY, position_gain=float(gains[0]), slot_gain=float(gains[1]), damping=float(gains[2]))
    original = (run_pilot.DelayTubeSafetyScenario, execution.project_joint_queue_command,
                run_pilot.pilot.vmas.make_env, run_pilot.instance.branch_rollout_by_code,
                run_pilot.commitment.fork_env, run_pilot.ResidualPolicyAction)
    captured, policies = [], []

    def maker(*args, **kwargs):
        env = original[2](*args, **kwargs)
        if isinstance(env.scenario, QueueScenario):
            captured.append(env)
        return env

    def eligible_branch(policy, env, codes, eligible, *args, **kwargs):
        env.scenario.joint_adapter.episodes = eligible.nonzero().flatten().tolist()
        return original[3](policy, env, codes, eligible, *args, **kwargs)

    def actor_factory(*args):
        policy = ActorOnlyPolicy(*args)
        policies.append(policy)
        return policy

    run_pilot.DelayTubeSafetyScenario = QueueScenario
    execution.project_joint_queue_command = fast_project_joint_queue_command
    run_pilot.pilot.vmas.make_env = maker
    run_pilot.instance.branch_rollout_by_code = eligible_branch
    run_pilot.commitment.fork_env = thin_diagnostic_fork
    run_pilot.ResidualPolicyAction = actor_factory
    torch.set_num_threads(1)
    records = []
    try:
        for baseline in reference["records"]:
            if baseline["method"] != "frozen_DASR_plus_joint_queue":
                continue
            actor = baseline["actor"]
            folder = out / actor
            spec = dict(actor=actor, scene_seed=8421004, fault_seed=9421004,
                        episodes=48, horizon=600, gate={"horizon": 8},
                        planner={"maximum_rounds": 6, "soft_wall_seconds": 20.})
            captured.clear()
            begin = time.perf_counter()
            summary = run_pilot.run("frozen_dasr", spec, primary, recovery, folder)
            elapsed = time.perf_counter() - begin
            assert len(captured) == 1
            adapter = captured[0].scenario.joint_adapter
            assert adapter.record and adapter.episodes is None
            assert len(adapter.command_rows) == 600 and len(adapter.trace) == 600 * 48
            assert policies[-1].calls == 600
            arrays = {key: np.stack([r[key] for r in adapter.command_rows], axis=1) for key in ("before", "after")}
            with np.load(folder / "execution.npz") as execution_log:
                assert np.array_equal(execution_log["intended"], arrays["after"])
            np.savez_compressed(folder / "joint_command_trace.npz", **arrays)
            run_pilot.write(folder / "joint_projection.json", adapter.trace)
            check_pairing(ROOT / baseline["folder"], folder)
            records.append(dict(actor=actor, folder=str(folder.relative_to(ROOT)),
                baseline_folder=baseline["folder"], baseline_summary=baseline["summary"], summary=summary,
                actual_root_actor_only_calls=policies[-1].calls, pairing_verified=True,
                seconds_including_load=elapsed, removed="DASR residual and trigger only",
                retained="actor, CBF, compensation, CMR, joint queue projection"))
            run_pilot.write(out / "partial.json", dict(complete=False, records=records))
            print(json.dumps(dict(actor=actor, completed=summary["completed"],
                contact_frames=summary["contact_frames"], mean_steps=summary["mean_steps"], seconds=elapsed)), flush=True)
        assert len(records) == 3
        run_pilot.write(out / "results.json", dict(complete=True, records=records,
            fresh_confirmatory=False, unique_scene_clusters=48, actor_rows=144,
            new_full_rollouts=144, theoretical_novelty_established=False, objective_achieved=False))
    finally:
        (run_pilot.DelayTubeSafetyScenario, execution.project_joint_queue_command,
         run_pilot.pilot.vmas.make_env, run_pilot.instance.branch_rollout_by_code,
         run_pilot.commitment.fork_env, run_pilot.ResidualPolicyAction) = original


if __name__ == "__main__":
    main()
