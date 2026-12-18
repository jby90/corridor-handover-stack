"""Independent signed-distance audit of the six frozen factual batches."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
from research.physical_clearance_audit_v1.geometry import gaps
from research.probabilistic_hold_reference_v1.run import read, write, load, digest


def main():
    out = HERE / "runs"
    out.mkdir(exist_ok=False)
    paths = list(HERE.glob("*.py")) + list(HERE.glob("*.md"))
    write(out / "source_lock.json", {str(p.relative_to(ROOT)): digest(p) for p in paths})
    records = []
    padding = np.r_[np.zeros(10), np.full(20, 4 / 600)]
    original = read(HERE.parent / "runtime_execution_sets_v1/runs/results.json")
    for row in original["records"]:
        folder = ROOT / row["folder"]
        trajectory = load(next(folder.glob("task_preserving*.npz")))
        native = load(folder / "native_substeps.npz")
        geometry = load(HERE.parent / "native_position_projection_v1/runs" / row["actor"] /
            row["method"] / "prefix_corrected.npz")
        centers = geometry["predicted_wall_centers"][:, :, :, 0]
        angles = geometry["predicted_wall_angles"][:, :, :, 0]
        positions = np.concatenate((native["positions"], trajectory["positions"][:, 1:, None]), axis=2)
        literal = gaps(positions, centers[:, :, None], angles[:, :, None])
        expanded = literal - padding
        count = (expanded < 0).sum(-1)
        expected = np.concatenate((native["contact"], native["endpoint"][:, :, None]), axis=2)
        mismatch = count != expected
        active = native["active"]
        raw_union = (literal < 0).any((-1, -2)) & active
        native_union = (expected > 0).any(-1) & active
        events = []
        for episode, frame in np.argwhere(raw_union | native_union):
            values = literal[episode, frame]
            minimum = float(values.min())
            sample, pair = np.unravel_index(values.argmin(), values.shape)
            events.append(dict(episode=int(episode), frame=int(frame), native_contact=bool(native_union[episode, frame]),
                literal_overlap=bool(raw_union[episode, frame]), minimum_literal_gap_m=minimum,
                minimum_sample=int(sample), minimum_pair_index=int(pair)))
        np.savez_compressed(out / f"{row['actor']}_{row['method']}.npz", literal_gap=literal,
            independently_padded_count=count, original_contact_count=expected, active=active)
        record = dict(actor=row["actor"], method=row["method"], original_folder=row["folder"],
            native_contact_frames=int(native_union.sum()), literal_overlap_frames=int(raw_union.sum()),
            native_contact_episodes=int(native_union.any(1).sum()), literal_overlap_episodes=int(raw_union.any(1).sum()),
            native_count_disagreements=int(mismatch.sum()),
            smallest_absolute_expanded_gap_at_disagreement_m=float(np.abs(expanded[mismatch]).min()) if mismatch.any() else None,
            minimum_active_literal_gap_m=float(literal[active].min()), events=events)
        records.append(record)
        write(out / "partial.json", dict(complete=False, records=records))
        print({k: v for k, v in record.items() if k != "events"}, flush=True)
    write(out / "results.json", dict(complete=True, records=records, read_only=True, new_efficacy_rollouts=0,
        native_definition_unchanged=True, literal_overlap_is_not_continuous_time_metric=True,
        original_theory=False, objective_achieved=False))


if __name__ == "__main__":
    main()
