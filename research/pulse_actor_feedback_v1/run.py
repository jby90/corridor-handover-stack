"""Prespecified full-actor-feedback development gate on outcome-selected pulses."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from dataclasses import replace
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(HERE.parent / "joint_queue_reference_v1")]

import numpy as np
import torch
from vmas.simulator.core import World

from research.probabilistic_hold_reference_v1.run import read, write, load, digest
from run_reference import run_pilot, execution, check_pairing
from research.substep_jump_reference_v1.run import FullScenario, save_substeps
from research.substep_jump_reference_v1.projection import project_substep_jump
from research.joint_queue_necessity_v1.run import ActorOnlyPolicy
from research.joint_policy_continuation_v1.diagnostic_copy import thin_diagnostic_fork
from research.native_substep_contact_v1.physics import ContactRecorder
from research.continuous_temperature_reference_v1.native_baselines import simple_command
from research.pulse_actor_feedback_v1.injection import Injection


def compare_trajectory(folder, original_folder, source=None):
    a, b = load(next(folder.glob("task_preserving*.npz"))), load(next(original_folder.glob("task_preserving*.npz")))
    force, old_force = load(folder / "execution.npz"), load(original_folder / "execution.npz")
    native, old_native = load(folder / "native_substeps.npz"), load(original_folder / "native_substeps.npz")
    keys = ("positions", "action", "actor_action", "stage", "complete", "contact")
    if source is None:
        for key in keys:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        for key in ("intended", "delivered", "delayed", "gains", "delays", "held", "noise"):
            np.testing.assert_array_equal(force[key], old_force[key], err_msg=key)
        for key in ("positions", "contact", "endpoint"):
            np.testing.assert_array_equal(native[key], old_native[key], err_msg=key)
        return dict(factual_all_arrays_exact=True)
    e, t = source["episode"], source["frame"]
    others = np.arange(48) != e
    for key in keys:
        np.testing.assert_array_equal(a[key][others], b[key][others], err_msg=f"other47 {key}")
        stop = t + 1 if key == "positions" else t
        np.testing.assert_array_equal(a[key][e, :stop], b[key][e, :stop], err_msg=f"prequery {key}")
    for key in ("intended", "delivered"):
        np.testing.assert_array_equal(force[key][e, :t], old_force[key][e, :t], err_msg=f"prequery {key}")
    for key in ("positions", "contact", "endpoint"):
        np.testing.assert_array_equal(native[key][others], old_native[key][others], err_msg=f"other47 {key}")
    steps = lambda data: int(data["complete"][e].argmax()) + 1 if data["complete"][e].any() else 600
    def outcome(data, nc):
        active = np.arange(600) < steps(data)
        union = ((nc["contact"][e] > 0).any(-1) | (nc["endpoint"][e] > 0)) & active
        return dict(completed=bool(data["complete"][e].any()), steps=steps(data),
            native_contact_frames=int(union.sum()), native_contact_times=np.flatnonzero(union).tolist())
    centroid = np.linalg.norm(a["positions"][e].mean(-2) - b["positions"][e].mean(-2), axis=-1)
    position_changed = (a["positions"][e] != b["positions"][e]).any((-1, -2))
    action_changed = (a["actor_action"][e] != b["actor_action"][e]).any((-1, -2))
    return dict(unaffected_47_episodes_exact=True, prequery_exact=True,
        first_three_poststep_states_exact=bool(np.array_equal(a["positions"][e, t:t + 4], b["positions"][e, t:t + 4])),
        first_position_change=int(np.flatnonzero(position_changed)[0]) if position_changed.any() else None,
        first_actor_action_change=int(np.flatnonzero(action_changed)[0]) if action_changed.any() else None,
        maximum_centroid_change_m=float(centroid.max()), factual=outcome(b, old_native), intervention=outcome(a, native))


def main():
    out = HERE / "runs"
    out.mkdir(exist_ok=False)
    prior_audit = read(HERE.parent / "continuous_temperature_reference_v1/stage_audit.json")
    for key, expected in prior_audit["hashes"].items():
        assert digest(ROOT / key) == expected, key
    primary = read(ROOT / "results/c3mr_contact_mitigation_final_protocol_v1/protocol.json")
    run_pilot.verify_protocol(primary)
    early = read(HERE.parent / "continuous_temperature_reference_v1/earlier_runs/results.json")
    cases = [r for r in early["records"] if r["nontrivial_current_change"]]
    assert [r["snapshot"] for r in cases] == [4, 8, 13, 15, 19]
    original = read(HERE.parent / "runtime_execution_sets_v1/runs/results.json")["records"]
    conditions = list(dict.fromkeys((r["source"]["actor"], r["source"]["method"]) for r in cases))
    jobs = [(actor, method, "replay", None) for actor, method in conditions]
    jobs += [(r["source"]["actor"], r["source"]["method"], arm, r) for r in cases
             for arm in ("optimized_pulse", "pair_repulsion_2")]
    paths = list(HERE.glob("*.py")) + list(HERE.glob("*.md"))
    paths += [ROOT / key for key in read(HERE.parent / "runtime_execution_sets_v1/runs/source_lock.json")]
    write(out / "source_lock.json", {str(p.relative_to(ROOT)): digest(p) for p in paths})
    write(out / "config.json", dict(jobs=[dict(actor=a, controller=m, arm=u, snapshot=None if r is None else r["snapshot"])
        for a, m, u, r in jobs], episodes=48, horizon=600, independent_fresh_scenes=0, outcome_selected_queries=True))
    gains = read(ROOT / "results/stronger_controls_test_v1/protocol.json")["frozen_selection"]["selected"]["gains"]
    recovery = replace(run_pilot.RECOVERY, position_gain=float(gains[0]), slot_gain=float(gains[1]), damping=float(gains[2]))
    saved = (run_pilot.DelayTubeSafetyScenario, execution.project_joint_queue_command, run_pilot.pilot.vmas.make_env,
        run_pilot.instance.branch_rollout_by_code, run_pilot.commitment.fork_env, run_pilot.ResidualPolicyAction, World.step)
    captured, policies, monitor_slot, context_slot = [], [], [None], [None]
    use_dasr = False

    def step(world):
        monitor = monitor_slot[0]
        if monitor is not None and world is monitor.world:
            monitor.frame += 1
            monitor.substep = -1
        return saved[6](world)

    def maker(*args, **kwargs):
        env = saved[2](*args, **kwargs)
        if isinstance(env.scenario, FullScenario):
            captured.append(env)
            context_slot[0].register(env.scenario)
            monitor = ContactRecorder(env.scenario.world, 600)
            monitor.frame = -1
            monitor.__enter__()
            monitor_slot[0] = monitor
        return env

    def eligible(policy, env, codes, mask, *args, **kwargs):
        env.scenario.joint_adapter.episodes = mask.nonzero().flatten().tolist()
        return saved[3](policy, env, codes, mask, *args, **kwargs)

    def factory(*args):
        policy = saved[5](*args) if use_dasr else ActorOnlyPolicy(*args)
        policies.append(policy)
        return policy

    run_pilot.DelayTubeSafetyScenario = FullScenario
    execution.project_joint_queue_command = project_substep_jump
    run_pilot.pilot.vmas.make_env = maker
    run_pilot.instance.branch_rollout_by_code = eligible
    run_pilot.commitment.fork_env = thin_diagnostic_fork
    run_pilot.ResidualPolicyAction = factory
    World.step = step
    torch.set_num_threads(1)
    records = []
    try:
        for actor, method, arm, case in jobs:
            use_dasr = method.endswith("_DASR")
            baseline = next(r for r in original if r["actor"] == actor and r["method"] == method)
            name = f"{actor}_{method}_{arm}" + ("" if case is None else f"_{case['snapshot']:02d}")
            folder = out / name
            if case is None:
                context = Injection()
            else:
                data = load(ROOT / case["source"]["path"])
                if arm == "optimized_pulse":
                    command = load(HERE.parent / "continuous_temperature_reference_v1/native_counterfactual_retry3" /
                        f"snapshot_{case['snapshot']:02d}/native.npz")["snapped_plan"][0]
                else:
                    command = simple_command(data, arm)
                context = Injection(case["source"], command, data["nominal"], data["positions"])
            captured.clear()
            begin = time.perf_counter()
            print(dict(start=name, completed_jobs=len(records)), flush=True)
            with context:
                context_slot[0] = context
                spec = dict(actor=actor, scene_seed=8421004, fault_seed=9421004, episodes=48, horizon=600,
                    gate={"horizon": 8}, planner={"maximum_rounds": 6, "soft_wall_seconds": 20.})
                summary = run_pilot.run("frozen_dasr", spec, primary, recovery, folder)
            assert len(captured) == 1 and len(context.events) == (0 if case is None else 1)
            monitor = monitor_slot[0]
            assert monitor.frame == 599 and monitor.substep == 2
            native = save_substeps(folder, monitor)
            monitor.__exit__()
            monitor_slot[0] = None
            sc = captured[0].scenario
            calls = len(policies[-1].traces[id(sc)]) if use_dasr else policies[-1].calls
            assert calls == 600
            check_pairing(ROOT / baseline["folder"], folder)
            comparison = compare_trajectory(folder, ROOT / baseline["folder"], None if case is None else case["source"])
            write(folder / "intervention.json", dict(events=context.events, comparison=comparison))
            record = dict(actor=actor, controller=method, arm=arm, snapshot=None if case is None else case["snapshot"],
                folder=str(folder.relative_to(ROOT)), original_folder=baseline["folder"], summary=summary, substeps=native,
                comparison=comparison, root_actor_feedback_calls=calls, seconds=time.perf_counter() - begin)
            records.append(record)
            write(out / "partial.json", dict(complete=False, records=records))
            print(dict(finished=name, comparison=comparison, seconds=record["seconds"]), flush=True)
        write(out / "results.json", dict(complete=True, records=records, full_feedback_batches=len(records),
            target_interventions=10, independent_new_scenes=0, outcome_selected_development=True,
            generic_causal_controller=False, recursive_safety_established=False, theory_originality_established=False,
            objective_achieved=False))
    except Exception:
        write(out / "failure.json", dict(complete=False, finished_records=len(records), traceback=traceback.format_exc()))
        raise
    finally:
        if monitor_slot[0] is not None:
            monitor_slot[0].__exit__()
        (run_pilot.DelayTubeSafetyScenario, execution.project_joint_queue_command, run_pilot.pilot.vmas.make_env,
         run_pilot.instance.branch_rollout_by_code, run_pilot.commitment.fork_env, run_pilot.ResidualPolicyAction, World.step) = saved


if __name__ == "__main__":
    main()
