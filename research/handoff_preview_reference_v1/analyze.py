import numpy as np
from research.handoff_preview_reference_v1.common import HERE, ROOT, read, write, assert_lock
from research.capture_mission_transition_analysis_v1.analyze import profile, describe
from research.mission_clearance_reference_v1.metrics import evaluate
from research.strong_reference_seed_transfer_v1.analysis.evaluate import compare_tapes
from research.causal_capture_planning_reference_v1.planner import Config
from research.rotating_capture_reference_v1.planner import forecast_context
from research.handoff_preview_reference_v1.planner import PreviewProblem
from research.projected_capture_bound_reference_v1.capture import assignments


if __name__ == '__main__':
    assert not (HERE / 'analysis.json').exists()
    assert_lock()
    assert read(HERE / 'evaluation.json')['complete']
    jobs = {}
    for name in ('old', 'new'):
        folder = HERE / 'runs' / name / 'runs/raw'
        duration, rows = profile(folder)
        baselines = {}
        current = evaluate(folder / 'native_run/strongest_arm')
        for label, directory in (('shared_public', 'shared_public_model_reference_v1'),
                                 ('previous_capture', 'capture_full_mission_reference_v1')):
            other = ROOT / 'research' / directory / 'runs' / name / 'runs/raw'
            old_duration, old_rows = profile(other)
            delta = duration-old_duration
            compare_tapes(current, evaluate(other / 'native_run/strongest_arm'))
            baselines[label] = dict(stage_changes={stage: describe(delta[:, i]) for i, stage in enumerate(('A', 'B', 'C'))},
                total_change=describe(delta.sum(1)), baseline_rows=old_rows,
                B_faster_C_slower=int(((delta[:, 1] < 0) & (delta[:, 2] > 0)).sum()),
                B_faster_but_total_not_faster=int(((delta[:, 1] < 0) & (delta.sum(1) >= 0)).sum()))
        events = [e for e in read(folder / 'capture_events.json') if e['kind'] == 'entry']
        plan_checks = []
        with np.load(next((folder / 'native_run/strongest_arm').glob('task_preserving*.npz'))) as task:
            for event in events:
                ep, root = event['episode'], event['root']
                np.testing.assert_array_equal(event['next_target'], task['waypoint_positions'][ep, 2])
                if not event['accepted']:
                    continue
                h = event['horizon']
                with np.load(folder / 'capture_plans' / f'scene{ep:02d}_root{root:03d}.npz') as z:
                    context = {key: z[key].copy() for key in z.files if key not in ('commands', 'horizon', 'next_target')}
                    query = event['queries'][-1]
                    full = np.asarray(query['selected_preview_commands'])
                    np.testing.assert_array_equal(full[:h], z['commands'])
                    predicted, _ = forecast_context(context, h)
                    slots = predicted['slots'][assignments(5)[query['selected_assignment']]]
                    check = PreviewProblem(predicted, h, z['next_target'], Config()).check(full, slots)
                    assert check['accepted']
                    plan_checks.append(dict(episode=ep, **check))
        jobs[name] = dict(stage_means=duration.mean(0).tolist(), current_rows=rows, baselines=baselines,
            selected_full_preview_checks=plan_checks, public_next_waypoint_matches_mission=True,
            no_downstream_success_or_future_truth_input=True)
    assert_lock()
    write(HERE / 'analysis.json', dict(complete=True, jobs=jobs, original_theory=False,
        independent_superiority=False, new_complete_task_missions=0, goal_achieved=False))
    print({k: dict(stage_means=v['stage_means'], changes={n:b['total_change'] for n,b in v['baselines'].items()})
        for k,v in jobs.items()}, flush=True)
