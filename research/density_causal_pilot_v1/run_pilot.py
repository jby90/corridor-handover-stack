"""Fresh paired GPU-actor rollouts with no case-specific intervention schedule."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT/"src"), str(HERE.parent/"density_panel_v1"),
    str(HERE.parent/"density_speed_v1"), str(HERE.parent/"cooperative_feedback_v1")]
# Import isolated native dependencies before legacy observer-path manipulation.
import run_panel
from accelerate import installed
from runtime_policy import GpuPolicy
from adapter import CausalAdapter
import live_adapter
from controller import assert_transmitted_bookkeeping
from scripts import cmr_commitment_search as commitment
from scripts import cmr_instance_saliency as instance
from scripts import run_task_preserving_cmr_pilot as pilot
from scripts.run_c3mr_contact_mitigation_prospective import ResidualPolicyAction, PAIRING_KEYS, verify_protocol
from scripts.run_c3mr_stress_calibration import PROFILES
from scripts.run_task_preserving_benchmark import reference_pd_action
from scripts.run_stronger_controls import load_actor
from scripts.evaluate_online_terminal import RECOVERY
from tcfm_mappo.delay_lead_ablation import DelayLeadAblationForkEnvFactory
from tcfm_mappo.predictive_delay_safety import DelayTubeSafetyScenario
from tcfm_mappo.heterogeneous_execution import FAULT_CONDITIONS, heterogeneous_execution_trace


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()), encoding="utf-8")


def run(arm, protocol, primary, recovery, output):
    output.mkdir(exist_ok=False)
    actor = next(a for a in primary["actors"] if a["label"] == protocol["actor"])
    path = ROOT/actor["run"]
    actor_protocol = read(path/"protocol.json")
    solver = run_panel.planner(arm == "original_causal")
    original_solve = live_adapter.solve
    call_index = 0
    def solve(state, unused):
        nonlocal call_index
        call_index += 1
        write(output/f"request_{call_index:03d}.json", state)
        begin = time.perf_counter()
        with installed():
            result = solver.plan(state, rounds=protocol["planner"]["maximum_rounds"],
                per_case_seconds=protocol["planner"]["soft_wall_seconds"])
        result.update(observed_state=state, measured_solve_seconds=time.perf_counter()-begin,
            request_index=call_index, original_only=arm == "original_causal",
            execution_semantics="idealized_synchronous_frozen_simulation_state")
        result["deadline_met"] = result["measured_solve_seconds"] <= state["dt"]
        result["equivalent_control_periods"] = int(np.ceil(result["measured_solve_seconds"]/state["dt"]))
        write(output/f"response_{call_index:03d}.json", result)
        return result
    live_adapter.solve = solve
    original = (pilot.TaskPreservingDynamicScenario, commitment.commitment_query_release,
        pilot.vmas.make_env, pilot.DYNAMIC_CONFIG, pilot.policy_action)
    experiment = None
    created = []
    factory = DelayLeadAblationForkEnvFactory(original[2], "full")
    def make_env(*args, **kwargs):
        env = factory(*args, **kwargs)
        adapter = CausalAdapter(env, protocol["gate"], enabled=arm != "frozen_dasr")
        env.scenario.heterogeneous_channel.apply = adapter
        created.append(adapter)
        return env
    try:
        experiment = load_actor("cc_mdfp", actor_protocol, path/"final_actor.pt", output/"load_actor")
        policy = GpuPolicy(experiment.policy)
        pilot.DYNAMIC_CONFIG = dict(PROFILES[primary["stress_profile"]])
        pilot.TaskPreservingDynamicScenario = lambda reference_mode: DelayTubeSafetyScenario(
            reference_mode, "affine", fault_condition=FAULT_CONDITIONS[primary["condition"]],
            fault_seed=protocol["fault_seed"], fault_horizon=protocol["horizon"],
            lead_scale=primary["lead_scale"], delay_tube_scale=0.)
        pilot.vmas.make_env = make_env
        pilot.policy_action = ResidualPolicyAction(primary["method"]["trigger"], primary["method"]["separation"])
        commitment.commitment_query_release = lambda policy, env, query, step, **kwargs: instance.instance_saliency_query_release(
            policy, env, query, step, fallback_action=lambda sc: reference_pd_action(sc, pilot.RECOVERY_CONFIG), **kwargs)
        print(f"Start causal pilot {arm}, {protocol['episodes']} episodes, GPU actor", flush=True)
        pilot.evaluate("commitment_cmr", policy, actor_protocol["task"], recovery,
            protocol["scene_seed"], protocol["episodes"], protocol["horizon"], output)
        assert len(created) == 1
        adapter = created[0]
        sc = factory.instances[0].scenario
        assert_transmitted_bookkeeping(sc)
        np.savez_compressed(output/"execution.npz", **{k: v.cpu().numpy() for k, v in heterogeneous_execution_trace(sc).items()})
        write(output/"adapter_events.json", adapter.events)
        write(output/"adapter_trace.json", adapter.trace)
        write(output/"trigger_trace.json", adapter.trigger_trace)
        with np.load(next(output.glob("task_preserving*.npz"))) as d:
            done = d["complete"].any(1)
            steps = np.where(done, d["complete"].argmax(1)+1, protocol["horizon"])
            burden = ((d["contact"] > 0)&(np.arange(protocol["horizon"])[None] < steps[:, None])).sum(1)
        answers = [e["result"] for e in adapter.events.values()]
        summary = dict(arm=arm, complete=True, episodes=protocol["episodes"], completed=int(done.sum()),
            contact_frames=int(burden.sum()), contact_episodes=int((burden > 0).sum()),
            safe_success=int((done&(burden == 0)).sum()), mean_steps=float(steps.mean()),
            attempts=len(answers), accepted=sum(r["accepted"] for r in answers),
            deadline_misses=sum(not r["deadline_met"] for r in answers if "deadline_met" in r),
            core_seconds=sum(r.get("measured_solve_seconds", 0.) for r in answers),
            gate_evaluations=adapter.gate_evaluations, attempts_per_episode=adapter.attempts.tolist(),
            maximum_clipping=max((r["clipping"] for r in adapter.trace), default=0.),
            per_episode=[dict(episode=i, completed=bool(done[i]), steps=int(steps[i]), contact_frames=int(burden[i]))
                for i in range(protocol["episodes"])])
        write(output/"summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return summary
    finally:
        live_adapter.solve = original_solve
        (pilot.TaskPreservingDynamicScenario, commitment.commitment_query_release,
            pilot.vmas.make_env, pilot.DYNAMIC_CONFIG, pilot.policy_action) = original
        if experiment is not None:
            experiment.close()


def main():
    out = HERE/"pilot"
    out.mkdir(exist_ok=False)
    protocol = read(HERE/"protocol.json")
    primary = read(ROOT/"results/c3mr_contact_mitigation_final_protocol_v1/protocol.json")
    verify_protocol(primary)
    shared = read(ROOT/"results/stronger_controls_test_v1/protocol.json")
    gains = shared["frozen_selection"]["selected"]["gains"]
    recovery = replace(RECOVERY, position_gain=float(gains[0]), slot_gain=float(gains[1]), damping=float(gains[2]))
    torch.set_num_threads(1)
    paths = list(HERE.glob("*.py"))+[HERE/"protocol.json"]
    for name in ("cooperative_feedback_v1", "density_panel_v1", "density_anytime_v1",
            "density_speed_v1", "density_gradient_v1", "density_hold_risk_v1", "censored_refresh_cs_v1"):
        paths += list((HERE.parent/name).glob("*.py"))
    write(out/"source_lock.json", {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    summaries = []
    for arm in protocol["arms"]:
        summaries.append(run(arm, protocol, primary, recovery, out/arm))
        write(out/"summaries_partial.json", summaries)
    with np.load(out/protocol["arms"][0]/"execution.npz") as base:
        for arm in protocol["arms"][1:]:
            with np.load(out/arm/"execution.npz") as d:
                assert all(np.array_equal(base[k], d[k]) for k in ("gains", "delays", "held", "noise"))
    with np.load(next((out/protocol["arms"][0]).glob("task_preserving*.npz"))) as base:
        for arm in protocol["arms"][1:]:
            with np.load(next((out/arm).glob("task_preserving*.npz"))) as d:
                assert all(np.array_equal(base[k], d[k]) for k in PAIRING_KEYS)
    write(out/"summary.json", dict(complete=True, physical_pairing_passed=True, arms=summaries,
        scope=protocol["phase"], execution=protocol["execution"]))
    print("Causal pilot complete; scene and exogenous-shock pairing verified.", flush=True)


if __name__ == "__main__":
    main()
