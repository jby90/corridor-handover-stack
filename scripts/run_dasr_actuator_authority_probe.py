"""Local oracle pair interventions with exact physical replay controls."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import smoke_counterfactual_clone as smoke  # noqa: E402
from tcfm_mappo.actuator_authority_audit import pair_channel_authority  # noqa: E402
from tcfm_mappo.predictive_delay_safety import DelayTubeSafetyScenario  # noqa: E402

PROTOCOL = ROOT / "results/dasr_actuator_authority_protocol_v1/protocol.json"
OUTPUT = ROOT / "results/dasr_actuator_authority_probe_v1"
ARCHIVE = ROOT / "results/c3mr_contact_mitigation_final_replication_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_state(env, episode, pair):
    first, second = (env.agents[index] for index in pair)
    delta = first.state.pos[episode] - second.state.pos[episode]
    distance = torch.linalg.vector_norm(delta)
    axis = delta / distance.clamp_min(1e-9)
    speed = ((first.state.vel[episode] - second.state.vel[episode]) * axis).sum()
    return axis, float(distance), float(speed)


class PairActuatorOverride:
    def __init__(self, env, episode, pair):
        self.env = env
        self.episode = episode
        self.pair = pair
        self.original_apply = env.scenario.heterogeneous_channel.apply
        self.trace = []

    def __call__(self, intended):
        axis, distance, speed = pair_state(self.env, self.episode, self.pair)
        replaced = intended.clone()
        replaced[self.episode, self.pair[0]] = axis.sign()
        replaced[self.episode, self.pair[1]] = -axis.sign()
        delivered, diagnostics = self.original_apply(replaced)
        first, second = self.pair
        radial = ((delivered[self.episode, first] / self.env.agents[first].mass
                   - delivered[self.episode, second] / self.env.agents[second].mass) * axis).sum()
        self.trace.append({
            "distance_before_m": distance, "radial_speed_before_mps": speed,
            "delivered_radial_acceleration": float(radial),
            "held": diagnostics["held"][self.episode, list(self.pair)].tolist(),
            "commands": replaced[self.episode, list(self.pair)].tolist(),
        })
        return delivered, diagnostics


def contact_state(env, episode, pair):
    scenario = env.scenario
    overlaps = []
    walls = []
    for i, agent in enumerate(env.agents):
        for j in range(i + 1, len(env.agents)):
            if bool(scenario.world.is_overlapping(agent, env.agents[j])[episode]):
                overlaps.append([i, j])
        for wall in scenario.walls:
            if bool(scenario.world.is_overlapping(agent, wall)[episode]):
                walls.append({"robot": i, "wall": wall.name})
    target = sorted(pair) in overlaps
    if len(overlaps) != int(scenario.agent_collision_count[episode]) or len(walls) != int(scenario.wall_collision_count[episode]):
        raise RuntimeError("Overlap identity differs from simulator contact counts")
    return {
        "target_contact": target, "any_contact": bool(overlaps or walls),
        "other_pair_contact": any(p != sorted(pair) for p in overlaps),
        "wall_contact": bool(walls), "pairs": overlaps, "walls": walls,
        "target_distance_m": pair_state(env, episode, pair)[1],
    }


def metrics(trace, initial_distance):
    return {
        **{key + "_frames": sum(row[key] for row in trace) for key in (
            "target_contact", "any_contact", "other_pair_contact", "wall_contact")},
        "minimum_target_distance_m": min([initial_distance] + [row["target_distance_m"] for row in trace]),
    }


def assert_factual(env, positions, contact, step, label):
    actual = torch.stack([agent.state.pos for agent in env.agents], 1)
    if not torch.equal(actual, positions[:, step + 1]) or not torch.equal(env.scenario.collision_count, contact[:, step]):
        raise RuntimeError(f"Factual replay differs at {label}/{step}")


def make_environment(primary, spec):
    parent = json.loads((ROOT / spec["run"] / "protocol.json").read_text(encoding="utf-8"))
    torch.manual_seed(primary["scene_seed"])
    np.random.seed(primary["scene_seed"])
    scenario = DelayTubeSafetyScenario(
        "continuous", "affine", fault_condition=smoke.FAULT_CONDITIONS[primary["condition"]],
        fault_seed=primary["fault_seed"], fault_horizon=primary["horizon"],
        lead_scale=primary["lead_scale"], delay_tube_scale=0.0,
    )
    config = dict(parent["task"])
    config.pop("max_steps", None)
    config.pop("reference_method", None)
    config.update(smoke.pilot.SAFETY)
    config.update(smoke.PROFILES[primary["stress_profile"]], episode_mode="mission",
                  geometry_split="train", task_sequence_split="passage",
                  safety_filter_mode="cbf", tracking_gain=0.0)
    factory = smoke.DelayLeadAblationForkEnvFactory(smoke.pilot.vmas.make_env, "full")
    wrapper = factory(scenario, num_envs=primary["episodes_per_actor"], device="cpu",
                      seed=primary["scene_seed"], continuous_actions=True,
                      max_steps=primary["horizon"], **config)
    wrapper.reset()
    return wrapper._base_env


def run_probe(base, case, lead, follow, actions, intended, delivered_archive, positions, contact):
    episode, pair = case["episode"], case["pair"]
    start = case["first_contact_step"] - lead
    axis, distance, speed = pair_state(base, episode, pair)
    masses = axis.new_tensor([agent.mass for agent in base.agents])
    authority = pair_channel_authority(
        base.scenario.heterogeneous_channel, intended[:, start:start + follow].transpose(0, 1),
        episode, pair, axis, masses,
    )
    factual = copy.deepcopy(base)
    branch = copy.deepcopy(base)
    for env in (factual, branch):
        channel, original = env.scenario.heterogeneous_channel, base.scenario.heterogeneous_channel
        if not torch.equal(channel.force_noise, original.force_noise) or not torch.equal(channel.hold_table, original.hold_table):
            raise RuntimeError("Physical clone erased actual shocks")
    hook = PairActuatorOverride(branch, episode, pair)
    branch.scenario.heterogeneous_channel.apply = hook
    factual_trace, probe_trace = [], []
    for step in range(start, start + follow):
        factual.step(list(actions[:, step].unbind(1)))
        assert_factual(factual, positions, contact, step, case["actor"])
        if not torch.equal(factual.scenario.post_cbf_intended_force, intended[:, step]) or not torch.equal(factual.scenario.post_cbf_delivered_force, delivered_archive[:, step]):
            raise RuntimeError("Factual actuator delivery differs from archive")
        branch.step(list(actions[:, step].unbind(1)))
        factual_trace.append({"step": step, **contact_state(factual, episode, pair)})
        probe_trace.append({"step": step, **contact_state(branch, episode, pair)})
    factual_metrics = metrics(factual_trace, distance)
    probe_metrics = metrics(probe_trace, distance)
    return {
        "actor": case["actor"], "episode": episode, "pair": pair,
        "first_contact_step": case["first_contact_step"], "start_step": start,
        "lead_steps": lead, "follow_steps": follow,
        "initial_distance_m": distance, "initial_radial_speed_mps": speed,
        "true_pair_gains": base.scenario.heterogeneous_channel.gains[episode, pair].tolist(),
        "true_pair_delays_steps": base.scenario.heterogeneous_channel.delays[episode, pair].tolist(),
        "authority": {key: value.tolist() if isinstance(value, torch.Tensor) else value for key, value in authority.items()},
        "factual": factual_metrics, "probe": probe_metrics,
        "target_avoided_in_window": probe_metrics["target_contact_frames"] == 0,
        "any_contact_avoided_in_window": probe_metrics["any_contact_frames"] == 0,
        "increased_other_contact_burden": any(probe_metrics[key] > factual_metrics[key] for key in (
            "other_pair_contact_frames", "wall_contact_frames")),
        "factual_trace": factual_trace, "probe_trace": probe_trace, "actuator_trace": hook.trace,
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    primary = json.loads((ROOT / protocol["primary_protocol"]).read_text(encoding="utf-8"))
    hashes = {str(PROTOCOL.relative_to(ROOT)): digest(PROTOCOL)}
    for relative, expected in primary["source_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError(f"Frozen primary source changed: {relative}")
        hashes[relative] = expected
    cases = json.loads((ROOT / protocol["input_cases"]).read_text(encoding="utf-8"))
    cases = [case for case in cases if case["pair_contact_by_geometry"]]
    if len(cases) != 7:
        raise RuntimeError("Expected seven inspected pair failures")
    torch.set_num_threads(1)
    rows = []
    with torch.no_grad():
        for spec in primary["actors"]:
            selected = [case for case in cases if case["actor"] == spec["label"]]
            if not selected:
                continue
            directory = ARCHIVE / spec["label"] / "proposed"
            task_path = next(directory.glob("task_preserving*.npz"))
            execution_path = directory / "heterogeneous_execution.npz"
            for path in (task_path, execution_path):
                hashes[str(path.relative_to(ROOT))] = digest(path)
            with np.load(task_path, allow_pickle=False) as archive:
                actions, positions, contact = [torch.from_numpy(archive[key].copy()) for key in ("action", "positions", "contact")]
            with np.load(execution_path, allow_pickle=False) as archive:
                intended, delivered = [torch.from_numpy(archive[key].copy()) for key in ("intended", "delivered")]
            base = make_environment(primary, spec)
            if not torch.equal(torch.stack([agent.state.pos for agent in base.agents], 1), positions[:, 0]):
                raise RuntimeError("Initial scene differs")
            schedule = {}
            for case in selected:
                for lead in protocol["leads_before_first_contact_steps"]:
                    schedule.setdefault(case["first_contact_step"] - lead, []).append((case, lead))
            for step in range(max(case["first_contact_step"] for case in selected) + 1):
                for case, lead in schedule.get(step, []):
                    row = run_probe(base, case, lead, protocol["follow_steps"], actions, intended, delivered, positions, contact)
                    rows.append(row)
                    print(f"{spec['label']} ep{case['episode']} lead{lead}: target frames {row['factual']['target_contact_frames']} -> {row['probe']['target_contact_frames']}, other risk {row['increased_other_contact_burden']}", flush=True)
                base.step(list(actions[:, step].unbind(1)))
                assert_factual(base, positions, contact, step, spec["label"])
    by_lead = []
    for lead in protocol["leads_before_first_contact_steps"]:
        group = [row for row in rows if row["lead_steps"] == lead]
        if len(group) != 7 or any(row["factual"]["target_contact_frames"] == 0 for row in group):
            raise RuntimeError("Missing diagnosed factual contact")
        by_lead.append({
            "lead_steps": lead, "lead_seconds": lead * 0.1, "cases": len(group),
            "target_avoided": sum(row["target_avoided_in_window"] for row in group),
            "all_contact_avoided": sum(row["any_contact_avoided_in_window"] for row in group),
            "risk_transfer_cases": sum(row["increased_other_contact_burden"] for row in group),
            "factual_contact_frames": sum(row["factual"]["any_contact_frames"] for row in group),
            "probe_contact_frames": sum(row["probe"]["any_contact_frames"] for row in group),
        })
    hashes[str(Path(__file__).relative_to(ROOT))] = digest(Path(__file__))
    module = ROOT / "src/tcfm_mappo/actuator_authority_audit.py"
    hashes[str(module.relative_to(ROOT))] = digest(module)
    summary = {
        "scope": protocol["scope"], "inference": protocol["inference"],
        "exact_factual_replay": True, "physical_future_shocks_preserved": True,
        "unique_failure_cases": 7, "intervention_windows": len(rows), "dt_seconds": 0.1,
        "archived_actor_cmr_requests_replayed_not_recomputed": True,
        "post_safety_filter_override_not_deployable_policy": True,
        "by_lead": by_lead, "source_sha256": hashes,
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    smoke.write_json(OUTPUT / "cases.json", rows)
    smoke.write_json(OUTPUT / "summary.json", summary)
    print(json.dumps(by_lead, indent=2), flush=True)


if __name__ == "__main__":
    main()
