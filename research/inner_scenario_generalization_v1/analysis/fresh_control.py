import numpy as np
from collections import Counter
from pathlib import Path
from research.inner_scenario_generalization_v1.common import HERE, ROOT, NAMES, MATERIAL, read, write, digest, assert_lock


VALIDATION = 32


def choose(validation):
    means = validation.mean(-2)
    winner = means.argmin(-1)
    best = np.take_along_axis(means, winner[..., None], axis=-1)[..., 0]
    return np.where(means[..., 0] - best > MATERIAL, winner, 0)


if __name__ == '__main__':
    assert_lock()
    paths = [Path(__file__), HERE / 'analysis/FRESH_VALIDATION_CONTROL.md', HERE / 'cost_samples.npz']
    locked = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    write(HERE / 'analysis/fresh_control_source_lock.json', locked)
    with np.load(HERE / 'cost_samples.npz') as archive:
        fresh = archive['fresh'].astype(np.float64)
        active = archive['active']
    primary = np.array([r['both_fresh_means_reverse'] for r in read(HERE / 'results.json')['rows']]).reshape(5, 48)
    rows, choices, deltas = [], [], []
    for train, test in ((0, 1), (1, 0)):
        choice = choose(fresh[train, :, :, :VALIDATION])
        # The evaluation samples are from the independent family, never the selector.
        testing = fresh[test].mean(2)
        selected = np.take_along_axis(testing, choice[..., None], axis=-1)[..., 0]
        difference = selected - testing[..., 0]
        rows.append(dict(validation_family=train, testing_family=test,
            validation_replicas=VALIDATION, testing_replicas=512,
            choices=dict(Counter(NAMES[k] for k in choice[active])),
            heldout_cost_difference_mean=float(difference[active].mean()),
            heldout_better=int((active & (difference < -MATERIAL)).sum()),
            heldout_worse=int((active & (difference > MATERIAL)).sum()),
            heldout_materially_unchanged=int((active & (np.abs(difference) <= MATERIAL)).sum()),
            primary_reversal_cells=20,
            primary_reversal_cells_changed=int((primary & (choice != 0)).sum()),
            primary_reversal_cells_better=int((primary & (difference < -MATERIAL)).sum()),
            primary_reversal_cells_worse=int((primary & (difference > MATERIAL)).sum())))
        choices.append(choice); deltas.append(difference)
    np.savez_compressed(HERE / 'analysis/fresh_control_arrays.npz',
        choices=np.stack(choices), heldout_differences=np.stack(deltas), active=active)
    for relative, expected in locked.items():
        assert digest(ROOT / relative) == expected
    assert_lock()
    output = dict(complete=True, directions=rows, posthoc_ordinary_control=True,
        model_work_not_free_if_installed=128, new_native_missions=0,
        original_theory=False, independent_superiority=False, goal_achieved=False)
    write(HERE / 'analysis/fresh_control.json', output)
    print(output, flush=True)
