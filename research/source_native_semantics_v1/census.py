"""Posthoc premise relevance on all consumed trajectories; never an online model."""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from research.probabilistic_hold_reference_v1.run import digest
from research.native_prediction_attribution_v1.algebra import affine_next


def active_mask(complete):
    complete = np.asarray(complete, bool)
    if complete.ndim != 2:
        raise ValueError('Expected episode by frame completion flags')
    return np.cumsum(complete, axis=1) - complete == 0


def clipping_masks(truth):
    command = np.asarray(truth['intended'], np.float32)
    previous = np.concatenate((np.zeros_like(command[:, :1]), truth['delivered'][:, :-1]), axis=1)
    fresh = np.add(np.multiply(truth['gains'][..., None], truth['delayed'], dtype=np.float32),
                   truth['noise'], dtype=np.float32)
    preclip = np.where(truth['held'][..., None], previous, fresh)
    return np.any(np.abs(preclip) > 1, axis=-1), np.any(np.abs(fresh) > 1, axis=-1)


def summarize(truth, data, complete):
    active = np.broadcast_to(active_mask(complete)[..., None], truth['held'].shape)
    clip, fresh_outside = clipping_masks(truth)
    predicted_p, predicted_v = affine_next(data['before_position'], data['before_velocity'], truth['delivered'])
    poserr = np.max(np.abs(predicted_p - data['after_position']), axis=-1)
    velerr = np.max(np.abs(predicted_v - data['after_velocity']), axis=-1)
    bad_p, bad_v = poserr > 1e-5, velerr > 1e-5
    trusted = data['motion_trusted'].astype(bool)
    near_cap = np.linalg.norm(data['after_velocity'], axis=-1) >= .8 - 1e-4
    noise_nonzero = np.any(truth['noise'] != 0, axis=-1)
    conditions = {
        'force_clip_activated': clip,
        'fresh_candidate_outside_limits_before_hold': fresh_outside,
        'held_with_new_noise_suppressed': truth['held'] & noise_nonzero,
        'held': truth['held'], 'motion_trusted_after_transition': trusted,
        'near_speed_cap_endpoint': near_cap,
        'position_LTI_discrepancy': bad_p, 'velocity_LTI_discrepancy': bad_v,
        'either_LTI_discrepancy': bad_p | bad_v,
        'trusted_LTI_discrepancy': trusted & (bad_p | bad_v),
    }
    result = {}
    for label, mask in (('full', np.ones_like(active)), ('active', active)):
        selected_trusted = mask & trusted
        result[label] = {'robot_frames': int(mask.sum()),
                         **{key: int((value & mask).sum()) for key, value in conditions.items()},
                         'max_position_error': float(poserr[mask].max(initial=0)),
                         'max_velocity_error': float(velerr[mask].max(initial=0)),
                         'max_trusted_position_error': float(poserr[selected_trusted].max(initial=0)),
                         'max_trusted_velocity_error': float(velerr[selected_trusted].max(initial=0))}
    return result


def load_fields(path, fields):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in fields}


if __name__ == '__main__':
    out = HERE / 'census'
    out.mkdir(exist_ok=False)
    manifest_path = ROOT / 'research/mission_external_reference_v1/manifest.json'
    jobs = json.loads(manifest_path.read_text(encoding='utf-8'))['jobs']
    source_paths = [Path(__file__), HERE/'PROTOCOL.md', manifest_path,
                    ROOT/'research/native_prediction_attribution_v1/algebra.py',
                    ROOT/'src/tcfm_mappo/heterogeneous_execution.py']
    for job in jobs:
        base = ROOT / 'research/mission_external_reference_v1/runs' / job['id'] / 'native_run/strongest_arm'
        source_paths.extend([base/'execution.npz', next(base.glob('task_preserving*.npz')),
                             ROOT/'research/execution_guarantee_contract_v1/audit'/job['id']/'causal_state.npz'])
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in source_paths}
    (out/'source_lock.json').write_text(json.dumps(hashes, indent=2)+'\n', encoding='utf-8')
    rows = []
    for job in jobs:
        base = ROOT / 'research/mission_external_reference_v1/runs' / job['id'] / 'native_run/strongest_arm'
        truth = load_fields(base/'execution.npz', ('intended','delivered','gains','delays','noise','delayed','held'))
        data = load_fields(ROOT/'research/execution_guarantee_contract_v1/audit'/job['id']/'causal_state.npz',
                           ('before_position','after_position','before_velocity','after_velocity','motion_trusted','complete','sent_command'))
        task = load_fields(next(base.glob('task_preserving*.npz')), ('complete',))
        assert truth['held'].shape == (48,600,5)
        np.testing.assert_array_equal(data['sent_command'], truth['intended'])
        np.testing.assert_array_equal(task['complete'], data['complete'])
        row = {'job':job['id'], **summarize(truth, data, task['complete'])}
        rows.append(row)
        print(json.dumps(row), flush=True)
    totals = {label: {key: sum(row[label][key] for row in rows)
                      for key in rows[0][label] if not key.startswith('max_')} for label in ('full','active')}
    assert totals['full']['robot_frames'] == 864000
    assert hashes == {str(path.relative_to(ROOT)): digest(path) for path in source_paths}
    result = {'complete':True, 'all_six_jobs':len(rows)==6, 'rows':rows, 'totals':totals,
              'quarantined_posthoc_truth':True, 'new_native_trials':0, 'observer_replayed':False,
              'source_discrepancy_tolerance':1e-5, 'source_trajectory_model_equivalence_proved':False,
              'new_theory':False, 'goal_achieved':False}
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'complete':True,'totals':totals}), flush=True)
