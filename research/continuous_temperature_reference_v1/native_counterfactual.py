"""Native first-command/full-prefix interventions, NOT actor closed-loop tests."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "research/continuation_preflight_v1")]

import numpy as np
import torch

from native_contact_monitor import NativeContactMonitor
from research.native_substep_contact_v1.physics import make_world, ContactRecorder
from research.probabilistic_hold_reference_v1.mixture import compile_rows, numerical_check
from research.probabilistic_hold_reference_v1.run import read, write, load, digest

HERE = Path(__file__).resolve().parent


class RecordedChannel:
    """Validation-only physical channel: never provided to a planner."""
    def __init__(self, history, previous):
        self.history = [torch.as_tensor(x, dtype=torch.float32).clone() for x in history]
        self.previous = torch.as_tensor(previous, dtype=torch.float32).clone()

    def apply(self, command, gains, delays, noise, held):
        self.history.append(torch.as_tensor(command, dtype=torch.float32).clone())
        self.history = self.history[-4:]
        delayed = torch.zeros_like(self.previous)
        delays = torch.as_tensor(delays, dtype=torch.long)
        if delays.ndim == 1:
            delays = delays[None]
        for delay in range(4):
            source = self.history[-1 - delay] if len(self.history) > delay else torch.zeros_like(delayed)
            delayed = torch.where((delays == delay)[:, :, None], source, delayed)
        gains, noise, held = torch.as_tensor(gains, dtype=torch.float32), torch.as_tensor(noise, dtype=torch.float32), torch.as_tensor(held)
        if gains.ndim == 1:
            gains = gains[None]
        if noise.ndim == 2:
            noise = noise[None]
        if held.ndim == 1:
            held = held[None]
        noisy = gains[:, :, None] * delayed + noise
        delivered = torch.where(held[:, :, None], self.previous, noisy).clamp(-1., 1.)
        self.previous = delivered.clone()
        return delivered


def native_case(record, destination, first_command_override=None, intervention_label="optimized"):
    source = record["source"]
    actor, method, episode, start = [source[k] for k in ("actor", "method", "episode", "frame")]
    roots = read(HERE.parent / "runtime_execution_sets_v1/runs/results.json")["records"]
    original = next(r for r in roots if r["actor"] == actor and r["method"] == method)
    folder, length = ROOT / original["folder"], 25
    metadata = original["metadata"]
    assert metadata["masses"] == [1.] * 5 and metadata["drags"] == [.25] * 5
    assert metadata["dt"] == .1 and metadata["substeps"] == 3
    observed, physical = load(folder / "execution_sets.npz"), load(folder / "execution.npz")
    trajectory = load(next(folder.glob("task_preserving*.npz")))
    old_native = load(folder / "native_substeps.npz")
    geometry_path = HERE.parent / "native_position_projection_v1/runs" / actor / method / "prefix_corrected.npz"
    with np.load(geometry_path) as data_geometry:
        recorded_centers = data_geometry["predicted_wall_centers"][:, :, :, 0].copy()
        recorded_angles = data_geometry["predicted_wall_angles"][:, :, :, 0].copy()
    row = source["snapshot"]
    data = load(ROOT / source["path"])
    with np.load(HERE / f"earlier_runs/profile_{row:02d}.npz") as saved:
        plan = saved["probability"].copy()
    original_plan = plan.copy()
    if first_command_override is not None:
        plan = physical["intended"][episode, start:start + 7].copy()
        plan[0] = first_command_override
        if not np.isfinite(plan).all() or np.abs(plan).max() > 1.:
            raise ValueError("Mechanism baseline must obey the same physical input box")
    tiny = np.abs(plan[0] - data["nominal"]) <= 1e-6
    plan[0][tiny] = data["nominal"][tiny]
    risk_rows, risk_metadata = compile_rows(data, horizon=7)
    check = numerical_check(risk_rows, plan, record["diagnostic"]["reciprocal_temperature"])
    if first_command_override is None:
        assert check["probability_upper"] + risk_metadata["clipping_probability_upper"] <= .01 * (1 - 1e-6)
        assert check["minimum_deterministic_margin"] >= -1e-7
    cohort = 48
    selected = np.array([episode, cohort + episode, 2 * cohort + episode])
    commands = np.tile(physical["intended"][:, start:start + length], (3, 1, 1, 1))
    commands[selected[1], 0] = plan[0]
    commands[selected[2], :7] = plan
    positions = np.tile(trajectory["positions"][:, start], (3, 1, 1))
    world = make_world(positions)
    initial_velocity = observed["before_velocity"][:, start]
    for i, agent in enumerate(world.agents):
        agent.set_vel(torch.as_tensor(np.tile(initial_velocity[:, i], (3, 1))), batch_index=None)
    history = [np.tile(physical["intended"][:, t], (3, 1, 1)) for t in range(start - 3, start)]
    previous = np.tile(physical["delivered"][:, start - 1], (3, 1, 1))
    channel = RecordedChannel(history, previous)
    pose_rows, force_rows = [positions.copy()], []
    center_reconstruction_difference, angle_reconstruction_difference = 0., 0.
    centers = trajectory["corridor_center_trace"][:, start:start + length]
    directions = trajectory["corridor_direction_trace"][:, start:start + length]
    widths = trajectory["corridor_width"][:, start:start + length]
    with ContactRecorder(world, length) as recorder:
        for offset in range(length):
            t = start + offset
            center = torch.as_tensor(centers[:, offset])
            direction = torch.as_tensor(directions[:, offset])
            normal = torch.stack((-direction[:, 1], direction[:, 0]), -1)
            distance = torch.as_tensor(widths[:, offset]) / 2 + 1.5
            angle = torch.atan2(direction[:, 1], direction[:, 0])
            for w, sign in enumerate((1., -1.)):
                center_reconstruction_difference = max(center_reconstruction_difference,
                    float(np.max(np.abs((center + sign * distance[:, None] * normal).numpy() - recorded_centers[:, t, w]))))
                angle_reconstruction_difference = max(angle_reconstruction_difference, float(np.max(np.abs(angle.numpy() - recorded_angles[:, t, w]))))
            for w in range(4):
                # Exact recorded current wall state is a scoring-only simulator input.
                world.landmarks[w].set_pos(torch.tensor(np.tile(recorded_centers[:, t, w], (3, 1)), dtype=torch.float32), batch_index=None)
                world.landmarks[w].set_rot(torch.tensor(np.tile(recorded_angles[:, t, w, None], (3, 1)), dtype=torch.float32), batch_index=None)
            delivered = channel.apply(commands[:, offset], np.tile(physical["gains"][:, t], (3, 1)),
                np.tile(physical["delays"][:, t], (3, 1)), np.tile(physical["noise"][:, t], (3, 1, 1)),
                np.tile(physical["held"][:, t], (3, 1)))
            assert np.array_equal(delivered[:cohort].numpy(), physical["delivered"][:, t]), (source, t, "channel")
            force_rows.append(delivered.numpy().copy())
            for i, agent in enumerate(world.agents):
                agent.state.force = delivered[:, i].clone()
            recorder.frame, recorder.substep = offset, -1
            world.step()
            actual = torch.stack([a.state.pos for a in world.agents], 1).numpy().copy()
            assert np.array_equal(actual[:cohort], trajectory["positions"][:, t + 1]), (source, t, "position", float(np.max(np.abs(actual[:cohort] - trajectory["positions"][:, t + 1]))))
            pose_rows.append(actual)
        native_positions, magnitudes = recorder.positions.copy(), recorder.magnitudes.copy()
    assert np.array_equal(native_positions[:cohort], old_native["positions"][:, start:start + length])
    poses, forces = np.stack(pose_rows, 1), np.stack(force_rows, 1)
    others = np.arange(cohort) != episode
    for arm in (1, 2):
        assert np.array_equal(poses[arm * cohort:(arm + 1) * cohort][others], poses[:cohort][others]), "Unmodified cohort scenes changed"
    batch, count = cohort * 3, length * cohort * 3
    center = np.tile(centers, (3, 1, 1))
    direction = np.tile(directions, (3, 1, 1))
    width = np.tile(widths, (3, 1))
    endpoint = NativeContactMonitor(count, device="cuda").count(poses[:, 1:].reshape(count, 5, 2),
        center.reshape(count, 2), direction.reshape(count, 2), width.reshape(count)).cpu().numpy().reshape(batch, length)
    sub = NativeContactMonitor(count * 3, device="cuda").count(native_positions.reshape(count * 3, 5, 2),
        np.repeat(center[:, :, None], 3, 2).reshape(count * 3, 2),
        np.repeat(direction[:, :, None], 3, 2).reshape(count * 3, 2),
        np.repeat(width[:, :, None], 3, 2).reshape(count * 3)).cpu().numpy().reshape(batch, length, 3)
    assert np.array_equal(endpoint[:cohort], old_native["endpoint"][:, start:start + length])
    assert np.array_equal(sub[:cohort], old_native["contact"][:, start:start + length])
    all_arrays = dict(all_positions=poses, all_substep_positions=native_positions, all_intended=commands,
        all_delivered=forces, all_endpoint=endpoint, all_substep_contact=sub, selected_indices=selected)
    poses, forces, native_positions, commands, endpoint, sub, magnitudes = [array[selected] for array in
        (poses, forces, native_positions, commands, endpoint, sub, magnitudes)]
    union = (sub > 0).any(-1) | (endpoint > 0)
    arms = []
    names = ("factual_replay", "one_command_pulse", "seven_command_prefix") if first_command_override is None else (
        "factual_replay", intervention_label + "_pulse", intervention_label + "_same_recorded_suffix_duplicate")
    for arm, name in enumerate(names):
        centroid = np.linalg.norm(poses[arm].mean(-2) - poses[0].mean(-2), axis=-1)
        arms.append(dict(arm=name, native_union_contact_frames=int(union[arm].sum()),
            contact_frames_within_plan=int(union[arm, :7].sum()),
            contact_frames_after_plan=int(union[arm, 7:].sum()),
            maximum_centroid_displacement_from_factual_m=float(centroid.max()),
            delivered_force_squared_change=float(((forces[arm] - forces[0]) ** 2).sum() * .1)))
    destination.mkdir(exist_ok=False)
    np.savez_compressed(destination / "native.npz", positions=poses, substep_positions=native_positions,
        intended=commands, delivered=forces, endpoint=endpoint, substep_contact=sub, force_magnitude=magnitudes,
        original_plan=original_plan, snapped_plan=plan, **all_arrays)
    result = dict(complete=True, source=source, frames=length, arms=arms,
        factual_channel_and_positions_bitwise_equal=True, factual_native_contacts_exact=True,
        scalar_reconstruction_center_difference=center_reconstruction_difference,
        scalar_reconstruction_angle_difference=angle_reconstruction_difference,
        actual_recorded_wall_state_used_in_scoring=True,
        original_cohort_size_preserved=48, unaffected_cohort_scenes_bitwise_equal=True,
        first_command_numerical_snapping_threshold=1e-6, snapped_plan_risk=check,
        mechanism_baseline=first_command_override is not None,
        baseline_temperature_not_reoptimized=first_command_override is not None,
        suffix_recorded_not_feedback=True, true_future_used_only_in_physical_scoring=True,
        first_three_poststep_states_equal_one_pulse=bool(np.array_equal(poses[0, :4], poses[1, :4])),
        new_independent_tasks=0, actual_actor_closed_loop_efficacy=False,
        theory_originality_established=False, objective_achieved=False)
    write(destination / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="native_counterfactual_retry3")
    args = parser.parse_args()
    out = (HERE / args.output).resolve()
    if out.parent != HERE:
        raise ValueError("Keep independent attempts under this research directory")
    out.mkdir(exist_ok=False)
    evidence = read(HERE / "earlier_runs/results.json")
    assert evidence["complete"] and evidence["states"] == 20
    cases = [r for r in evidence["records"] if r["nontrivial_current_change"]]
    assert len(cases) == 5
    files = list(HERE.glob("*.py")) + list(HERE.glob("*.md"))
    write(out / "source_lock.json", {str(p.relative_to(ROOT)): digest(p) for p in files})
    records = []
    torch.set_num_threads(1)
    try:
        for record in cases:
            result = native_case(record, out / f"snapshot_{record['snapshot']:02d}")
            records.append(result)
            write(out / "partial.json", dict(complete=False, records=records))
            print(dict(snapshot=record["snapshot"], contacts=[a["native_union_contact_frames"] for a in result["arms"]],
                within_plan=[a["contact_frames_within_plan"] for a in result["arms"]]), flush=True)
        write(out / "results.json", dict(complete=True, records=records, interventions=5, native_branches=15,
            frames_per_branch=25, independent_tasks=0, suffix_is_recorded_commands=True,
            actor_closed_loop_efficacy=False, theory_originality_established=False, objective_achieved=False))
    except Exception:
        import traceback
        write(out / "failure.json", dict(complete=False, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
