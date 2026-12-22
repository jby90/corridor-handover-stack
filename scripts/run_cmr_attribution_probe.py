"""Same-state counterfactual attribution probe for Counterfactual Mode Release."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type
import vmas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.component_recovery_control import FAST, decode
from scripts.counterfactual_mode_release import (
    MODE_ORDER, RolloutRecord, enumerate_masks, mode_projectors,
    bounded_splice_modal_force, encode_preserving_actor, released_dof, select_release,
)
from scripts.diagnose_physical_terminal import fork_env, policy_action
from scripts.evaluate_physical_learning_safety import SAFETY, pd_action
from scripts.run_physical_learning_probe import contacts, digest, write_json
from scripts.run_width_ablation import read, load_actor, model_folder, verify_frozen
from scripts.width_reference_control import guide_scenario

PARENT = ROOT / "results/reference_width_ablation_v2"
SCENES = {"id": 2019221, "ood_narrow": 2029221}


def current_distance(s):
    positions = torch.stack([agent.state.pos for agent in s.world.agents], 1)
    target = s.waypoint_positions[torch.arange(s.world.batch_dim), s.stage]
    return torch.linalg.vector_norm(target - positions.mean(1), dim=-1)


def prefix_rollout(policy, env, steps):
    s = env.scenario
    obs = [s.observation(agent) for agent in env.agents]
    stages = [s.stage.clone()]
    distances = [current_distance(s)]
    prefix_contact = contacts(s) > 0
    for _ in range(steps):
        action = policy_action(policy, obs, s)
        obs, _, _, _ = env.step(list(action.unbind(1)))
        stages.append(s.stage.clone())
        distances.append(current_distance(s))
        prefix_contact |= s.collision_count > 0
    return torch.stack(stages, 1), torch.stack(distances, 1), prefix_contact


def stalled_at_fixed_prefix(stages, distances, window=50, minimum_progress=.02):
    if stages.shape[1] <= window:
        raise ValueError("prefix must exceed the stagnation window")
    current = stages[:, -1]
    same_stage = (stages[:, -window - 1:] == current[:, None]).all(1)
    progress = distances[:, -window - 1] - distances[:, -1]
    return same_stage & (progress < minimum_progress), progress


def branch_rollout(policy, env, mask, eligible, start_stage, fixed_target, steps):
    s = env.scenario
    obs = [s.observation(agent) for agent in env.agents]
    batch = s.world.batch_dim
    contact_count = torch.zeros(batch, dtype=torch.long)
    formation_valid = torch.ones(batch, dtype=torch.bool)
    max_formation_error = torch.zeros(batch)
    actor_deviation = torch.zeros(batch)
    modal_leakage = torch.zeros(batch)
    minimum_actuator_scale = torch.ones(batch)
    for _ in range(steps):
        actor_action = policy_action(policy, obs, s)
        pd = pd_action(s, FAST)
        positions = torch.stack([agent.state.pos for agent in env.agents], 1)
        actor_world = decode(actor_action, s.corridor_direction)
        pd_world = decode(pd, s.corridor_direction)
        proposal, actuator_scale = bounded_splice_modal_force(
            actor_world, pd_world, positions, s.corridor_direction, mask)
        minimum_actuator_scale = torch.minimum(
            minimum_actuator_scale,
            torch.where(eligible, actuator_scale, torch.ones_like(actuator_scale)))
        candidate = encode_preserving_actor(proposal, s.corridor_direction, actor_action)
        requested = decode(candidate, s.corridor_direction)
        action = torch.where(eligible[:, None, None], candidate, actor_action)
        actor_deviation += ((requested - actor_world).square().sum((1, 2)) * eligible)
        if mask:
            p = mode_projectors(positions)
            unreleased = [mode for mode in MODE_ORDER if mode not in mask]
            delta = (requested - actor_world).reshape(batch, -1)
            leakage = torch.zeros(batch)
            for mode in unreleased:
                leakage += torch.linalg.vector_norm(torch.einsum("bij,bj->bi", p[mode], delta), dim=-1)
            modal_leakage = torch.maximum(modal_leakage, leakage * eligible)
        obs, _, _, _ = env.step(list(action.unbind(1)))
        contact_count += ((s.collision_count > 0) & eligible).long()
        geometry_column = s._geometry_column_weight(torch.stack([a.state.pos for a in env.agents], 1).mean(1))
        task_ready = (geometry_column >= .5) | (s.task_formation_error <= .35)
        gate = (s.current_formation_error <= s.formation_tolerance) & task_ready
        formation_valid &= gate | ~eligible
        max_formation_error = torch.maximum(max_formation_error, s.current_formation_error * eligible)
    center = torch.stack([agent.state.pos for agent in env.agents], 1).mean(1)
    final_fixed_distance = torch.linalg.vector_norm(fixed_target - center, dim=-1)
    start_distance = torch.linalg.vector_norm(fixed_target - torch.stack(
        [agent.state.pos for agent in env.agents], 1).mean(1), dim=-1)
    # The caller overwrites progress using the pre-fork distance; this placeholder
    # keeps all branch quantities together without mutating the cloned state.
    stage_advanced = s.stage > start_stage
    return dict(contact_count=contact_count, formation_valid=formation_valid,
                max_formation_error=max_formation_error, actor_deviation=actor_deviation,
                modal_leakage=modal_leakage, final_fixed_distance=final_fixed_distance,
                minimum_actuator_scale=minimum_actuator_scale,
                placeholder_start_distance=start_distance, stage_advanced=stage_advanced,
                final_stage=s.stage.clone())


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frozen = verify_frozen(PARENT)
    model = model_folder(PARENT, "cc_mdfp", args.seed, args.width)
    actor_path = model / "final_actor.pt"
    parent = read(model / "protocol.json")
    scene_seed = SCENES[args.split]
    source_files = [Path(__file__), ROOT / "scripts/counterfactual_mode_release.py"]
    protocol = dict(kind="cmr_fixed_prefix_counterfactual_attribution_development",
        parent=str(PARENT), actor=str(actor_path.relative_to(ROOT)), actor_sha256=digest(actor_path),
        source_sha256={str(path.relative_to(ROOT)): digest(path) for path in source_files},
        seed=args.seed, width=args.width, split=args.split, scene_seed=scene_seed,
        episodes=args.episodes, prefix_steps=args.prefix, rollout_steps=args.rollout,
        mask_order=MODE_ORDER, masks=[mask_code_string(mask) for mask in enumerate_masks()],
        trigger="At the fixed prefix, current stage must be unchanged for 50 steps and net fixed-stage target progress must be <0.02 m.",
        recovery=f"From a deepcopy-identical state, roll every T/S/R/E force mask for {args.rollout} closed-loop steps. Recompute actor, current-reference PD and mode basis each step; uniformly scale the selected modal force correction to satisfy world and corridor actuator bounds, preserve all four non-force actor outputs bit-exactly, then apply the unchanged codec, CBF and dynamics.",
        criterion="Recoverable iff sampled contact-free, the mission formation gate holds at every rollout step, and the original stage advances or distance to its frozen target decreases by at least 0.05 m.",
        selection="Lexicographic: released scalar DOF, stage advancement, progress, actor-force deviation, mask bit code. No mask means explicit full-PD fallback requirement.",
        scope="Development attribution probe on a fixed-prefix stagnation cohort; not the final online CMR evaluation, independent test set, continuous safety proof, or SOTA result.")
    write_json(output / "protocol.json", protocol)
    torch.manual_seed(scene_seed)
    np.random.seed(scene_seed)
    cfg = dict(parent["task"])
    cfg.pop("max_steps")
    cfg.pop("reference_method")
    cfg.update(SAFETY, reference_width_source=args.width, episode_mode="mission", geometry_split=args.split)
    s = guide_scenario("cc_mdfp", 0.)
    env = vmas.make_env(s, num_envs=args.episodes, device="cpu", seed=scene_seed, **cfg)
    exp = load_actor(parent, actor_path, output / "load_actor")
    started = time.perf_counter()
    try:
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            env.reset()
            stages, distances, prefix_contact = prefix_rollout(exp.policy, env, args.prefix)
            eligible, observed_progress = stalled_at_fixed_prefix(stages, distances)
            start_stage = s.stage.clone()
            positions = torch.stack([agent.state.pos for agent in env.agents], 1)
            fixed_target = s.waypoint_positions[torch.arange(args.episodes), start_stage].clone()
            start_distance = torch.linalg.vector_norm(fixed_target - positions.mean(1), dim=-1)
            start_nondegenerate = mode_projectors(positions)["nondegenerate"]
            masks = enumerate_masks()
            per_mask = []
            for mask in masks:
                fork = fork_env(env)
                result = branch_rollout(exp.policy, fork, mask, eligible, start_stage,
                                        fixed_target, args.rollout)
                result["progress"] = start_distance - result["final_fixed_distance"]
                result["recoverable"] = eligible & (result["contact_count"] == 0) & result["formation_valid"] & (
                    result["stage_advanced"] | (result["progress"] >= .05))
                per_mask.append(result)
                assert torch.equal(torch.stack([a.state.pos for a in env.agents], 1), positions)
    finally:
        exp.close()
    array = lambda key: torch.stack([row[key] for row in per_mask], 0).numpy()
    mask_bits = np.asarray([[mode in mask for mode in MODE_ORDER] for mask in masks], dtype=bool)
    dof = np.asarray([[released_dof(mask, s.n_agents, bool(start_nondegenerate[episode]))
                       for episode in range(args.episodes)] for mask in masks])
    selected_codes = np.full(args.episodes, -1, dtype=int)
    fallback = np.zeros(args.episodes, dtype=bool)
    selected_dof = np.full(args.episodes, -1, dtype=int)
    for episode in np.flatnonzero(eligible.numpy()):
        records = [RolloutRecord(mask=mask, released_dof=int(dof[index, episode]),
            recoverable=bool(per_mask[index]["recoverable"][episode]),
            stage_advanced=bool(per_mask[index]["stage_advanced"][episode]),
            progress_m=float(per_mask[index]["progress"][episode]),
            actor_deviation=float(per_mask[index]["actor_deviation"][episode]),
            contact_count=int(per_mask[index]["contact_count"][episode]),
            max_formation_error=float(per_mask[index]["max_formation_error"][episode]))
            for index, mask in enumerate(masks)]
        selected, _ = select_release(records)
        if selected is None:
            fallback[episode] = True
        else:
            selected_codes[episode] = sum(1 << i for i, mode in enumerate(MODE_ORDER) if mode in selected.mask)
            selected_dof[episode] = selected.released_dof
    recoverable = array("recoverable")
    eligible_np = eligible.numpy()
    translation_index = masks.index(("T",))
    full_index = masks.index(MODE_ORDER)
    counts = Counter(mask_code_string(masks[code]) for code in selected_codes[eligible_np] if code >= 0)
    relative_required = eligible_np & (selected_codes >= 0) & ((selected_codes & 0b1110) != 0)
    data = dict(mask_bits=mask_bits, released_dof=dof, eligible=eligible_np,
        prefix_contact=prefix_contact.numpy(), prefix_stages=stages.numpy(), prefix_distances=distances.numpy(),
        observed_prefix_progress=observed_progress.numpy(), start_stage=start_stage.numpy(),
        start_distance=start_distance.numpy(), start_positions=positions.numpy(),
        nondegenerate=start_nondegenerate.numpy(), recoverable=recoverable,
        stage_advanced=array("stage_advanced"), progress=array("progress"),
        actor_deviation=array("actor_deviation"), contact_count=array("contact_count"),
        formation_valid=array("formation_valid"), max_formation_error=array("max_formation_error"),
        modal_leakage=array("modal_leakage"), minimum_actuator_scale=array("minimum_actuator_scale"),
        final_stage=array("final_stage"),
        selected_code=selected_codes, selected_dof=selected_dof, fallback=fallback)
    np.savez_compressed(output / "attribution.npz", **data)
    summary = dict(eligible_stalls=int(eligible_np.sum()),
        prefix_contact_eligible=int((eligible_np & prefix_contact.numpy()).sum()),
        actor_self_recoverable=int(recoverable[0, eligible_np].sum()),
        translation_recoverable=int(recoverable[translation_index, eligible_np].sum()),
        all_force_modes_recoverable=int(recoverable[full_index, eligible_np].sum()),
        any_mask_recoverable=int(recoverable[:, eligible_np].any(0).sum()),
        fallback_required=int(fallback[eligible_np].sum()),
        relative_mode_required=int(relative_required.sum()),
        selected_mask_counts=dict(sorted(counts.items())),
        elapsed_seconds=time.perf_counter() - started,
        trace_sha256=digest(output / "attribution.npz"))
    write_json(output / "summary.json", summary)
    assert digest(actor_path) == protocol["actor_sha256"]
    for name, expected in protocol["source_sha256"].items():
        assert digest(ROOT / name) == expected
    print(json.dumps(summary, indent=2), flush=True)


def mask_code_string(mask):
    return "".join(mode if mode in mask else "-" for mode in MODE_ORDER)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11, choices=(11, 22, 33))
    parser.add_argument("--width", default="observed", choices=("bound", "observed"))
    parser.add_argument("--split", default="ood_narrow", choices=tuple(SCENES))
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--prefix", type=int, default=200)
    parser.add_argument("--rollout", type=int, default=50)
    args = parser.parse_args()
    if min(args.episodes, args.rollout) < 1 or args.prefix <= 50:
        raise ValueError("positive episodes/rollout and prefix > 50 required")
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
