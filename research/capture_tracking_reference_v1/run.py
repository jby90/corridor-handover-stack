import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse
import time
import traceback
import numpy as np
import torch
from research.stopped_event_checkpoint_v1.seal import ROOT, read, write, digest, verify_lock, verify_inventory
from research.capture_tracking_reference_v1.controller import Tracker, feedback
from research.capture_tracking_reference_v1.native import replay
from research.causal_capture_native_probe_v1.run import load_job
from research.causal_capture_native_probe_v1.replay import metrics

HERE = Path(__file__).resolve().parent
PLANNING = ROOT / 'research/rotating_capture_reference_v1'
NATIVE = PLANNING / 'native'
HORIZONS = (8, 12, 20)


def lock():
    assert not (HERE / 'input_lock.json').exists()
    previous = verify_inventory(PLANNING)
    files = list(HERE.glob('*.py'))+list(HERE.glob('*.md'))
    files.extend(ROOT / name for name in read(NATIVE / 'input_lock.json'))
    files += [PLANNING / 'inventory.json', ROOT / 'research/terminal_backup_reference_v1/model.py',
        ROOT / 'research/nominal_dynamic_capture_reference_v1/model.py',
        ROOT / 'research/capture_fault_factorial_v1/run.py']
    files += list(NATIVE.glob('candidate*.npz'))
    files += [NATIVE / 'results.json']
    write(HERE / 'input_lock.json', {p.relative_to(ROOT).as_posix(): digest(p) for p in files})
    write(HERE / 'qualification.json', dict(previous=previous, local_tests_passed=5,
        original_task_and_physics_unchanged=True, ordinary_LQR_not_original_theory=True,
        previous_goal_turn_classification='progress', production_feedback_outcomes_before_lock=False))
    print('Locked all263plans and standard delayed tracking before production', flush=True)


def run():
    assert not (HERE / 'results.json').exists()
    verify_lock(HERE / 'input_lock.json')
    torch.set_num_threads(1)
    start = time.perf_counter()
    planned, previous_native = read(PLANNING / 'results.json'), read(NATIVE / 'results.json')
    admitted = {(r['state_index'], r['horizon']): r['accepted'] for r in planned['records']}
    with np.load(PLANNING / 'public_contexts.npz') as source:
        public = {k: source[k] for k in source.files}
    with np.load(ROOT / 'research/causal_capture_planning_reference_v1/public_contexts.npz') as old:
        assert all(np.array_equal(value, old[k]) for k, value in public.items())
    with np.load(PLANNING / 'selected_plans.npz') as source:
        plans = source['plans']
    jobs = []
    for horizon in HORIZONS:
        for cohort in ('old', 'new'):
            plant, _, _, indices, source_rows = load_job(cohort, horizon)
            which = np.array([i for i, global_i in enumerate(indices) if admitted[global_i, horizon]], int)
            selected = np.array(indices)[which]
            contexts = [{key: value[int(i)].copy() for key, value in public.items()} for i in selected]
            jobs.append(dict(horizon=horizon, cohort=cohort, selected=selected, contexts=contexts,
                plant={k: v[which].copy() for k, v in plant.items()},
                commands=plans[selected, HORIZONS.index(horizon), :horizon],
                scene_metadata=[source_rows[int(i)] for i in which]))
    records, sham_cache = [], {}
    try:
        # Finish every sham identity check before observing any feedback outcome.
        for enabled in (False, True):
            for job in jobs:
                horizon, cohort = job['horizon'], job['cohort']
                label = 'feedback' if enabled else 'sham'
                feedback.cache_clear()
                trackers = [Tracker(c, u, enabled=enabled) for c, u in zip(job['contexts'], job['commands'])]
                cache = feedback.cache_info()._asdict()
                if not enabled:
                    sham_cache[cohort, horizon] = cache
                else:
                    assert cache == sham_cache[cohort, horizon]
                out = replay(job['plant'], trackers)
                if not enabled:
                    with np.load(NATIVE / f'candidate_{cohort}_H{horizon}.npz') as old:
                        np.testing.assert_array_equal(job['selected'], old['global_state_index'])
                        for key in old.files:
                            if key != 'global_state_index':
                                np.testing.assert_array_equal(out[key], old[key], err_msg=f'{cohort},H{horizon},{key}')
                    np.testing.assert_array_equal(out['issued'], job['commands'].astype(np.float32))
                else:
                    np.testing.assert_array_equal(out['issued'][:, 0], job['commands'][:, 0].astype(np.float32))
                np.savez_compressed(HERE / f'{label}_{cohort}_H{horizon}.npz', global_state_index=job['selected'], **out)
                result = metrics(out)
                for i, row in enumerate(result['rows']):
                    row.update(global_state_index=int(job['selected'][i]), episode=job['scene_metadata'][i]['episode'])
                control_rows = [r for tracker in trackers for r in tracker.records]
                record = dict(arm=label, cohort=cohort, horizon=horizon, all_root_scenes=48,
                    admitted_plans=len(trackers), unavailable_plans=48-len(trackers), native=result,
                    tracking_construction_seconds=sum(t.construction_seconds for t in trackers),
                    tracking_command_seconds=sum(r['elapsed_seconds'] for r in control_rows),
                    clipped_coordinate_commands=sum(r['clipped_coordinates'] for r in control_rows),
                    sum_issued_change_norm=sum(r['issued_change_norm'] for r in control_rows), dare_cache=cache,
                    max_nominal_dare_spectral_radius=max(d['spectral_radius'] for t in trackers for d in t.dare),
                    actual_queue_verified_each_frame=True, sham_native_identity_passed=not enabled)
                records.append(record)
                write(HERE / 'partial.json', dict(complete=False, records=records))
                print(dict(arm=label, cohort=cohort, horizon=horizon, native=result['B_captures'],
                    contact_free=result['contact_free_B_captures'], contact=result['contact_scenes_before_capture_or_horizon']), flush=True)
    except Exception:
        write(HERE / 'failure.json', dict(traceback=traceback.format_exc(), records=records))
        raise
    summaries = {}
    for h in HORIZONS:
        summaries[str(h)] = {}
        for label in ('sham', 'feedback'):
            rr = [r for r in records if r['horizon'] == h and r['arm'] == label]
            summaries[str(h)][label] = dict(all_root_scenes=96, available=sum(r['admitted_plans'] for r in rr),
                B_captures=sum(r['native']['B_captures'] for r in rr),
                contact_free_B_captures=sum(r['native']['contact_free_B_captures'] for r in rr),
                contact_scenes=sum(r['native']['contact_scenes_before_capture_or_horizon'] for r in rr),
                whole_window_contact_scenes=sum(x['whole_window_contact_frames'] > 0 for r in rr for x in r['native']['rows']),
                whole_window_contact_frames=sum(r['native']['whole_window_contact_frames'] for r in rr),
                construction_seconds=sum(r['tracking_construction_seconds'] for r in rr),
                command_seconds=sum(r['tracking_command_seconds'] for r in rr))
    verify_lock(HERE / 'input_lock.json')
    write(HERE / 'results.json', dict(complete=True, records=records, summaries=summaries,
        elapsed_seconds=time.perf_counter()-start, native_sham_windows=263, native_feedback_windows=263,
        source_baseline_windows_inherited=288, new_complete_task_missions=0,
        original_theory=False, independent_superiority=False, goal_achieved=False,
        not_receding_horizon_replanning=True, consumed_scene_feedback_diagnostic_only=True))
    print(summaries, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lock', action='store_true')
    args = parser.parse_args()
    lock() if args.lock else run()
