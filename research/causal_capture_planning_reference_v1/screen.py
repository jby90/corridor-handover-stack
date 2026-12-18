import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse
import time
import traceback
import numpy as np
from research.stopped_event_checkpoint_v1.seal import ROOT, read, write, digest, verify_lock, verify_inventory
from research.causal_capture_planning_reference_v1.planner import plan_horizon, HorizonProblem, Config, validate
from research.mission_obstruction_audit_v1.geometry import padded_gaps
from research.projected_capture_bound_reference_v1.capture import assignments

HERE = Path(__file__).resolve().parent
PREVIOUS = ROOT / 'research/coupled_capture_reference_v1'
PROJECTED = ROOT / 'research/projected_capture_bound_reference_v1'
REFERENCE = ROOT / 'research/shared_public_model_reference_v1'
HORIZONS = (8, 12, 20)


def history_at(centers, angles, root):
    if root < 1:
        raise ValueError('Two observed poses required')
    return centers[root-1:root+1].copy(), angles[root-1:root+1].copy()


def lock():
    assert not (HERE / 'input_lock.json').exists()
    evidence = {folder.name: verify_inventory(folder) for folder in (PREVIOUS, PROJECTED, REFERENCE)}
    files = list(HERE.glob('*.py'))+list(HERE.glob('*.md'))
    files += [PREVIOUS / name for name in ('results.json', 'inventory.json', 'solver.py')]
    files += [PROJECTED / name for name in ('capture_curves.npz', 'capture.py', 'inventory.json')]
    files += [ROOT / name for name in ('research/substep_jump_reference_v1/projection.py',
        'research/mission_obstruction_audit_v1/geometry.py', 'research/physical_clearance_audit_v1/geometry.py',
        'research/stopped_event_checkpoint_v1/seal.py', 'research/nominal_dynamic_capture_reference_v1/model.py')]
    for cohort in ('old', 'new'):
        arm = REFERENCE / 'runs' / cohort / 'runs/raw/native_run/strongest_arm'
        files += [arm / 'actual_walls.npz', next(arm.glob('task_preserving*.npz'))]
    write(HERE / 'input_lock.json', {p.relative_to(ROOT).as_posix(): digest(p) for p in files})
    write(HERE / 'source_qualification.json', dict(previous_goal_turn_classification='progress',
        evidence=evidence, tests_passed=6, no_production_screens_before_lock=True,
        unchanged_original_task=True, same_states_not_independent=True))
    print('Locked all96 states and standard planning protocol before outcomes', flush=True)


def collect_contexts():
    rows = read(PREVIOUS / 'results.json')['rows']
    contexts = []
    with np.load(PROJECTED / 'capture_curves.npz') as source:
        for index, row in enumerate(rows):
            arm = REFERENCE / 'runs' / row['cohort'] / 'runs/raw/native_run/strongest_arm'
            with np.load(arm / 'actual_walls.npz') as walls:
                c, a = history_at(walls['centers'][row['episode']], walls['angles'][row['episode']], row['root'])
            keys = {'positions': 'p', 'velocities': 'v', 'queue': 'q', 'gains': 'g', 'delays': 'd', 'slots': 'slots', 'target': 'target'}
            context = {key: source[value][index].copy() for key, value in keys.items()}
            context.update(wall_centers_history=c, wall_angles_history=a)
            contexts.append(validate(context))
    return contexts


def run():
    assert not (HERE / 'results.json').exists() and not (HERE / 'partial.json').exists()
    verify_lock(HERE / 'input_lock.json')
    contexts = collect_contexts()
    np.savez_compressed(HERE / 'public_contexts.npz', **{k: np.stack([c[k] for c in contexts]) for k in contexts[0]})
    records = []
    plans = np.full((96, 3, 20, 5, 2), np.nan)
    start = time.perf_counter()
    try:
        for index, context in enumerate(contexts):
            for hi, horizon in enumerate(HORIZONS):
                result, plan = plan_horizon(context, horizon)
                result.update(state_index=index)
                if plan is not None:
                    plans[index, hi, :horizon] = plan
                records.append(result)
            write(HERE / 'partial.json', dict(complete=False, states_finished=index+1, records=records,
                  elapsed_seconds=time.perf_counter()-start))
            np.savez_compressed(HERE / 'selected_plans.npz', plans=plans)
            print(dict(states_finished=index+1, accepted_by_horizon={str(h): sum(r['accepted'] for r in records if r['horizon'] == h)
                for h in HORIZONS}, elapsed_seconds=round(time.perf_counter()-start, 2)), flush=True)
    except Exception:
        write(HERE / 'failure.json', dict(state_index=index, traceback=traceback.format_exc(), records=records))
        np.savez_compressed(HERE / 'selected_plans.npz', plans=plans)
        raise
    # Factual labels and future wall poses are used only after all plans freeze.
    rows = read(PREVIOUS / 'results.json')['rows']
    audits = []
    for record in records:
        index, horizon = record['state_index'], record['horizon']
        row = rows[index]
        base = dict(state_index=index, cohort=row['cohort'], episode=row['episode'], root=row['root'],
                    horizon=horizon, accepted=record['accepted'])
        if record['accepted']:
            hi = HORIZONS.index(horizon)
            plan = plans[index, hi, :horizon]
            problem = HorizonProblem(contexts[index], horizon, Config())
            check = problem.check(plan, contexts[index]['slots'][assignments(5)[record['selected_assignment']]])
            assert check['accepted']
            p, _ = problem.rollout(plan)
            frame = np.r_[0, [j+(s == 3) for j in range(horizon) for s in range(4)]].astype(int)
            arm = REFERENCE / 'runs' / row['cohort'] / 'runs/raw/native_run/strongest_arm'
            with np.load(arm / 'actual_walls.npz') as walls:
                actual_c = walls['centers'][row['episode'], row['root']+frame]
                actual_a = walls['angles'][row['episode'], row['root']+frame]
            literal, padded = padded_gaps(p, actual_c, actual_a)
            angle_error = np.arctan2(np.sin(actual_a-problem.angles), np.cos(actual_a-problem.angles))
            base.update(causal_predicted_min_gap_m=check['minimum_padded_gap_m'],
                actual_wall_posthoc_min_gap_m=float(padded.min()),
                actual_wall_posthoc_min_literal_gap_m=float(literal.min()),
                actual_wall_posthoc_geometry_breach=bool(padded.min() < 0),
                max_wall_center_prediction_error_m=float(np.linalg.norm(actual_c-problem.centers, axis=-1).max()),
                max_wall_angle_prediction_error_rad=float(np.abs(angle_error).max()),
                factual_wait=row['factual_wait_frames'], factual_minus_nominal_horizon=row['factual_wait_frames']-horizon,
                no_native_stochastic_or_attainable_savings_claim=True)
        audits.append(base)
    groups = {}
    for horizon in HORIZONS:
        selected = [r for r in records if r['horizon'] == horizon]
        aa = [r for r in audits if r['horizon'] == horizon and r['accepted']]
        groups[str(horizon)] = dict(states=96, accepted=len(aa), no_plan=96-len(aa),
            attempts=sum(len(r['attempts']) for r in selected),
            accepted_actual_wall_geometry_breaches=sum(r['actual_wall_posthoc_geometry_breach'] for r in aa),
            nominal_horizon_less_than_factual=sum(r['factual_minus_nominal_horizon'] > 0 for r in aa),
            nominal_horizon_equal_factual=sum(r['factual_minus_nominal_horizon'] == 0 for r in aa),
            nominal_horizon_greater_factual=sum(r['factual_minus_nominal_horizon'] < 0 for r in aa),
            median_total_planning_seconds=float(np.median([r['elapsed_seconds'] for r in selected])),
            maximum_total_planning_seconds=float(max(r['elapsed_seconds'] for r in selected)))
    verify_lock(HERE / 'input_lock.json')
    write(HERE / 'results.json', dict(complete=True, states=96, horizons=HORIZONS, records=records,
        posthoc_audits=audits, summaries=groups, elapsed_seconds=time.perf_counter()-start,
        goal_achieved=False, original_theory=False, independent_superiority=False, new_native_missions=0,
        new_worlds=0, pure_nominal_model=True))
    print(groups, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lock', action='store_true')
    args = parser.parse_args()
    lock() if args.lock else run()
