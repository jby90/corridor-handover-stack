import numpy as np
from research.native_24scene_mechanism_ablation_v1.common import (
    HERE,
    HEADROOM_CHECK,
    HEADROOM_BATCH,
    NEW_SCENE_CHECK,
    TERMINAL_REUSE,
    MODES,
    UPSTREAM_ROLLOUTS_RAW1024,
    UPSTREAM_ROLLOUTS_PLAIN992,
    jobs,
    linked,
    output,
    folder,
    load,
    read,
    write,
    verify,
    pair_inputs,
    verify_plain992_no_validation,
)
from research.paired_margin_future_check_v1.metrics import task_metrics
from research.physical_clearance_audit_v1.geometry import gaps
from research.cvar_new_scene_checkpoint_v1.audit import acceptance
from research.scenario_cvar_filter_v1.solver import TOLERANCE
from research.stopped_event_checkpoint_v1.seal import verify_inventory


def count_row_solvers(row, active_worlds_mask=None):
    qp_calls = 0
    lp_calls = 0
    local_qp_worlds = 0
    for it in row['iterations']:
        for e, sol in enumerate(it['solvers']):
            if active_worlds_mask is not None and not active_worlds_mask[e]:
                continue
            if sol.get('inactive', False):
                continue
            local_qp_worlds += 1
            qp_calls += len(sol.get('QP', []))
            if sol.get('LP_status') is not None:
                lp_calls += 1
    return dict(local_qp_worlds=local_qp_worlds, qp_calls=qp_calls, lp_calls=lp_calls)


def inspect_job(item):
    out = output(item)
    path = out / 'result.json'
    result = read(path) if path.exists() else dict(complete=False, failure='No result file')
    if not result.get('complete'):
        return (
            dict(
                **item,
                program_complete=False,
                failure=result.get('failure'),
                physical_work=result.get('physical_work'),
                safety_unknown=True,
            ),
            None,
            None,
        )
    specification = result['actual_specification']
    assert specification['actor'] == 'actor_seed22'
    for key in ('scene_seed', 'fault_seed'):
        assert specification[key] == item[key]
    assert specification['episodes'] == 6 and specification['horizon'] == 600
    native = folder(item)
    task = load(next(native.glob('task_preserving*.npz')))
    sub = load(native / 'native_substeps.npz')
    walls = load(native / 'actual_walls.npz')
    execution = load(native / 'execution.npz')
    metric, active = task_metrics(task, sub)
    gs = gaps(sub['positions'], walls['centers'][:, :, None], walls['angles'][:, :, None])
    ge = gaps(task['positions'][:, 1:], walls['centers'], walls['angles'])
    overlap = (gs < 0).any((2, 3)) | (ge < 0).any(2)
    metric.update(
        overlap_frames=(overlap & active).sum(1).tolist(),
        min_literal_gap_m=[float(min(gs[e, active[e]].min(), ge[e, active[e]].min())) for e in range(6)],
    )

    active_world_roots = int(active.sum())
    active_batch_mask = active.any(axis=0)
    active_batch_frames = int(active_batch_mask.sum())

    if item['mode'] in ('point_proj', 'nominal', 'CVaR'):
        val_audit = verify_plain992_no_validation(out)
        base_work = dict(
            upstream_stack='plain992_plus_public_causal_estimation_plus_capture_bridge',
            sampling_rollouts_per_world_root=992 * 4,
            refinement_forward_rollouts_per_world_root=13 * 4,
            refinement_gradient_rollouts_per_world_root=8 * 4,
            mean_cost_validation_rollouts_per_world_root=0,
            rollouts_per_world_root=UPSTREAM_ROLLOUTS_PLAIN992,
            root_model_frame_work=600 * 6 * 12 * UPSTREAM_ROLLOUTS_PLAIN992,
            active_world_roots=active_world_roots,
            active_upstream_model_frames=active_world_roots * 12 * UPSTREAM_ROLLOUTS_PLAIN992,
            validation_audit=val_audit,
        )
    else:
        config = result['actual_controller']
        assert config['samples'] == 1024 and config['replicas'] == 4 and config['horizon'] == 12
        assert config['temperature'] == 0.01 and config['seed'] == 917501
        assert load(out / 'refinement.npz')['accepted_steps'].shape == (600, 6)
        base_work = dict(
            upstream_stack='raw1024_no_capture_bridge',
            sampling_rollouts_per_world_root=1024 * 4,
            refinement_forward_rollouts_per_world_root=13 * 4,
            refinement_gradient_rollouts_per_world_root=8 * 4,
            mean_cost_validation_rollouts_per_world_root=0,
            rollouts_per_world_root=UPSTREAM_ROLLOUTS_RAW1024,
            root_model_frame_work=600 * 6 * 12 * UPSTREAM_ROLLOUTS_RAW1024,
            active_world_roots=active_world_roots,
            active_upstream_model_frames=active_world_roots * 12 * UPSTREAM_ROLLOUTS_RAW1024,
        )

    if item['mode'] in ('nominal', 'CVaR'):
        rows = read(out / 'filter_rows.json')
        assert len(rows) == 600
        plans = load(out / 'projected_plans.npz')['plans']
        np.testing.assert_array_equal(execution['intended'], plans[:, :, 0].swapaxes(0, 1))
        total_filter_frames = sum(int(r['hypothetical_scenario_frames']) for r in rows)
        active_batch_filter_frames = sum(
            int(rows[t]['hypothetical_scenario_frames']) for t in range(600) if active_batch_mask[t]
        )
        post_batch_filter_frames = sum(
            int(rows[t]['hypothetical_scenario_frames']) for t in range(600) if not active_batch_mask[t]
        )
        active_initial_triggers = sum(
            int(rows[t]['before_CVaR_m'][e] > TOLERANCE) for t in range(600) for e in range(6) if active[e, t]
        )
        active_residual_failures = sum(
            int(not rows[t]['sampled_feasible'][e]) for t in range(600) for e in range(6) if active[e, t]
        )
        all600_solvers = [count_row_solvers(rows[t]) for t in range(600)]
        active_world_solvers = [count_row_solvers(rows[t], active[:, t]) for t in range(600)]
        extra = dict(
            filter_scenario_trajectories=sum(int(r['scenario_trajectories']) for r in rows),
            filter_hypothetical_frames=total_filter_frames,
            active_batch_frames=active_batch_frames,
            active_batch_filter_frames=active_batch_filter_frames,
            post_batch_completion_filter_frames=post_batch_filter_frames,
            active_initial_risk_triggers=active_initial_triggers,
            active_residual_risk_failures=active_residual_failures,
            sampled_risk_failures=sum(sum(not v for v in r['sampled_feasible']) for r in rows),
            all600_local_qp_worlds=sum(x['local_qp_worlds'] for x in all600_solvers),
            all600_qp_calls=sum(x['qp_calls'] for x in all600_solvers),
            all600_lp_calls=sum(x['lp_calls'] for x in all600_solvers),
            active_world_local_qp_worlds=sum(x['local_qp_worlds'] for x in active_world_solvers),
            active_world_qp_calls=sum(x['qp_calls'] for x in active_world_solvers),
            active_world_lp_calls=sum(x['lp_calls'] for x in active_world_solvers),
            filter_seconds=float(sum(r['elapsed_seconds'] for r in rows)),
            reference_single_copy_filter_frames=(
                total_filter_frames // 64 if item['mode'] == 'nominal' else None
            ),
            reference_v3_terminal_reuse_filter_frames=total_filter_frames - 600 * 6 * 64 * 12,
        )
    else:
        if item['mode'] == 'point_proj':
            assert len(read(out / 'filter_rows.json')) == 0
            joint = load(native / 'joint_command_trace.npz')
            np.testing.assert_array_equal(joint['after'], execution['intended'])
        extra = dict(
            filter_scenario_trajectories=0,
            filter_hypothetical_frames=0,
            active_batch_frames=active_batch_frames,
            active_batch_filter_frames=0,
            post_batch_completion_filter_frames=0,
            active_initial_risk_triggers=None,
            active_residual_risk_failures=None,
            sampled_risk_failures=None,
            all600_local_qp_worlds=0,
            all600_qp_calls=0,
            all600_lp_calls=0,
            active_world_local_qp_worlds=0,
            active_world_qp_calls=0,
            active_world_lp_calls=0,
            filter_seconds=None,
            reference_single_copy_filter_frames=None,
            reference_v3_terminal_reuse_filter_frames=None,
        )

    return (
        dict(
            **item,
            linked_not_reexecuted=linked(item),
            program_complete=True,
            **metric,
            **extra,
            base_work=base_work,
            independent_acceptance=acceptance(task),
            elapsed_seconds=float(result['elapsed_seconds']),
            physical_work=result['physical_work'],
        ),
        task,
        active,
    )


def summarize_mode(rows, mode):
    valid = [r for r in rows if r['program_complete']]
    assert len(valid) == 4, mode
    c_frames = [r['first_A_B_C'][e][2] for r in valid for e in range(6)]
    base_frames = sum(r['base_work']['root_model_frame_work'] for r in valid)
    filter_frames = sum(r['filter_hypothetical_frames'] for r in valid)
    active_world_roots = sum(r['base_work']['active_world_roots'] for r in valid)
    active_upstream_frames = sum(r['base_work']['active_upstream_model_frames'] for r in valid)
    active_batch_filter_frames = sum(r['active_batch_filter_frames'] for r in valid)
    post_batch_filter_frames = sum(r['post_batch_completion_filter_frames'] for r in valid)
    summary = dict(
        planned_worlds=24,
        completed=sum(sum(r['completed']) for r in valid),
        unknown_safety_worlds=0,
        mean_capped_C_frames=float(np.mean(c_frames)),
        median_capped_C_frames=float(np.median(c_frames)),
        contact_worlds=sum(sum(v > 0 for v in r['force_contact_frames']) for r in valid),
        contact_frames=sum(sum(r['force_contact_frames']) for r in valid),
        endpoint_contact_frames=sum(sum(r['endpoint_contact_frames']) for r in valid),
        all_horizon_force_frames=sum(sum(r['all_horizon_force_frames']) for r in valid),
        overlap_worlds=sum(sum(v > 0 for v in r['overlap_frames']) for r in valid),
        overlap_frames=sum(sum(r['overlap_frames']) for r in valid),
        min_literal_gap_m=float(min(min(r['min_literal_gap_m']) for r in valid)),
        upstream_rollouts_per_world_root=valid[0]['base_work']['rollouts_per_world_root'],
        validation_rollouts_per_world_root=0,
        base_model_frame_work=base_frames,
        extra_filter_frame_work=filter_frames,
        total_prediction_model_frames=base_frames + filter_frames,
        active_world_roots=active_world_roots,
        active_upstream_model_frames=active_upstream_frames,
        active_batch_frames=sum(r['active_batch_frames'] for r in valid),
        active_batch_filter_frames=active_batch_filter_frames,
        post_batch_completion_filter_frames=post_batch_filter_frames,
        active_upstream_plus_active_batch_filter_frames=active_upstream_frames + active_batch_filter_frames,
        all600_local_qp_worlds=sum(r['all600_local_qp_worlds'] for r in valid),
        all600_qp_calls=sum(r['all600_qp_calls'] for r in valid),
        all600_lp_calls=sum(r['all600_lp_calls'] for r in valid),
        active_world_local_qp_worlds=sum(r['active_world_local_qp_worlds'] for r in valid),
        active_world_qp_calls=sum(r['active_world_qp_calls'] for r in valid),
        active_world_lp_calls=sum(r['active_world_lp_calls'] for r in valid),
        non_contemporaneous_elapsed_seconds=float(sum(r['elapsed_seconds'] for r in valid)),
        non_contemporaneous_filter_seconds=(
            float(sum(r['filter_seconds'] for r in valid)) if valid[0]['filter_seconds'] is not None else None
        ),
    )
    if mode in ('nominal', 'CVaR'):
        summary['active_initial_risk_triggers'] = sum(r['active_initial_risk_triggers'] for r in valid)
        summary['active_initial_risk_trigger_rate'] = float(
            summary['active_initial_risk_triggers'] / active_world_roots
        )
        summary['active_residual_risk_failures'] = sum(r['active_residual_risk_failures'] for r in valid)
        summary['all600_sampled_risk_failures'] = sum(r['sampled_risk_failures'] for r in valid)
        summary['reference_v3_terminal_reuse_filter_frames'] = sum(
            r['reference_v3_terminal_reuse_filter_frames'] for r in valid
        )
        summary['reference_v3_terminal_reuse_total_prediction_frames'] = (
            base_frames + summary['reference_v3_terminal_reuse_filter_frames']
        )
    if mode == 'nominal':
        summary['reference_single_copy_filter_frames'] = sum(
            r['reference_single_copy_filter_frames'] for r in valid
        )
        summary['reference_single_copy_note'] = (
            'Hypothetical 1/64 single-copy reference only; actual executed budget charges all 64 duplicate copies.'
        )
    return summary


def compare_pair(rows, arm_a, arm_b):
    a_c = np.asarray([r['first_A_B_C'][e][2] for r in rows if r['mode'] == arm_a for e in range(6)], dtype=np.float64)
    b_c = np.asarray([r['first_A_B_C'][e][2] for r in rows if r['mode'] == arm_b for e in range(6)], dtype=np.float64)
    diff = a_c - b_c
    loo_means = [float(np.delete(diff, i).mean()) for i in range(len(diff))]
    batch_diffs = [float(diff[6 * b : 6 * (b + 1)].mean()) for b in range(4)]
    return dict(
        comparison=f'{arm_a}_vs_{arm_b}',
        paired_scenes=int(len(diff)),
        mean_delta_frames=float(diff.mean()),
        median_delta_frames=float(np.median(diff)),
        faster_count=int((diff < 0).sum()),
        tied_count=int((diff == 0).sum()),
        slower_count=int((diff > 0).sum()),
        batch_mean_deltas=batch_diffs,
        batch_faster_tied_slower=[
            int(sum(d < 0 for d in batch_diffs)),
            int(sum(d == 0 for d in batch_diffs)),
            int(sum(d > 0 for d in batch_diffs)),
        ],
        leave_one_scene_out_mean_min=float(min(loo_means)),
        leave_one_scene_out_mean_max=float(max(loo_means)),
        per_scene_deltas=diff.astype(int).tolist(),
    )


def audit_48scene_and_erratum():
    status48 = read(NEW_SCENE_CHECK / 'status.json')
    rows48 = status48['rows']
    assert len(rows48) == 16
    val_checks_48 = {}
    for r in rows48:
        run_root = NEW_SCENE_CHECK / 'runs' / r['name']
        val_checks_48[r['name']] = verify_plain992_no_validation(run_root)

    cvar_rows = [r for r in rows48 if r['mode'] == 'CVaR']
    nom_rows = [r for r in rows48 if r['mode'] == 'nominal']
    c_cvar = np.asarray([r['first_A_B_C'][e][2] for r in cvar_rows for e in range(6)], dtype=np.float64)
    c_nom = np.asarray([r['first_A_B_C'][e][2] for r in nom_rows for e in range(6)], dtype=np.float64)
    diff48 = c_cvar - c_nom
    most_favorable_idx = int(np.argmin(diff48))
    loo_without_most_favorable = float(np.delete(diff48, most_favorable_idx).mean())

    reuse_checks = {}
    for variant in ('v1_orig', 'v2_copy', 'v3_reuse'):
        run_root = TERMINAL_REUSE / 'runs' / variant
        reuse_checks[variant] = verify_plain992_no_validation(run_root)

    corrected_b0_base = 600 * 6 * 12 * UPSTREAM_ROLLOUTS_PLAIN992  # 175,046,400
    b0_v1_filter = 11962368
    b0_v3_saved = 2764800
    corrected_b0_base_plus_filter = corrected_b0_base + b0_v1_filter  # 187,008,768

    return dict(
        cvar_new_scene_check_48scenes=dict(
            planned_scenes=48,
            nominal=dict(
                completed=int(sum(sum(r['completed']) for r in nom_rows)),
                mean_first_C_frames=float(c_nom.mean()),
                contact_scenes=int(sum(sum(v > 0 for v in r['force_contact_frames']) for r in nom_rows)),
                contact_frames=int(sum(sum(r['force_contact_frames']) for r in nom_rows)),
                overlap_scenes=int(sum(sum(v > 0 for v in r['overlap_frames']) for r in nom_rows)),
                overlap_frames=int(sum(sum(r['overlap_frames']) for r in nom_rows)),
                min_literal_gap_m=float(min(min(r['min_literal_gap_m']) for r in nom_rows)),
                actual_filter_model_frames=int(sum(r['hypothetical_scenario_frames'] for r in nom_rows)),
                reference_single_copy_filter_frames=int(sum(r['hypothetical_scenario_frames'] for r in nom_rows) // 64),
                corrected_upstream_model_frames=8 * corrected_b0_base,
                corrected_total_prediction_model_frames=8 * corrected_b0_base
                + int(sum(r['hypothetical_scenario_frames'] for r in nom_rows)),
            ),
            CVaR=dict(
                completed=int(sum(sum(r['completed']) for r in cvar_rows)),
                mean_first_C_frames=float(c_cvar.mean()),
                contact_scenes=int(sum(sum(v > 0 for v in r['force_contact_frames']) for r in cvar_rows)),
                contact_frames=int(sum(sum(r['force_contact_frames']) for r in cvar_rows)),
                overlap_scenes=int(sum(sum(v > 0 for v in r['overlap_frames']) for r in cvar_rows)),
                overlap_frames=int(sum(sum(r['overlap_frames']) for r in cvar_rows)),
                min_literal_gap_m=float(min(min(r['min_literal_gap_m']) for r in cvar_rows)),
                actual_filter_model_frames=int(sum(r['hypothetical_scenario_frames'] for r in cvar_rows)),
                corrected_upstream_model_frames=8 * corrected_b0_base,
                corrected_total_prediction_model_frames=8 * corrected_b0_base
                + int(sum(r['hypothetical_scenario_frames'] for r in cvar_rows)),
            ),
            paired_completion_comparison=dict(
                mean_delta_C_frames=float(diff48.mean()),
                median_delta_C_frames=float(np.median(diff48)),
                faster_count=int((diff48 < 0).sum()),
                tied_count=int((diff48 == 0).sum()),
                slower_count=int((diff48 > 0).sum()),
                most_favorable_scene_index=most_favorable_idx,
                most_favorable_scene_delta_frames=int(diff48[most_favorable_idx]),
                mean_delta_leaving_out_most_favorable_frames=loo_without_most_favorable,
                conclusion=(
                    'On this single frozen actor and 48 paired development scenes, stochastic risk prediction '
                    'corresponds to fewer contacts and overlaps, without evidence of reliable speedup.'
                ),
            ),
            all_16_jobs_validation_evaluated_false=all(not v['evaluated_any'] for v in val_checks_48.values()),
        ),
        external_erratum_plain992_upstream_budget=dict(
            cause="parameter_information_routing_v1/run.py sets controller.MODE='plain992', so validation=False (0 validation rollouts).",
            old_incorrect_rollouts_per_world_root=4180,
            corrected_rollouts_per_world_root=UPSTREAM_ROLLOUTS_PLAIN992,
            raw1024_rollouts_per_world_root=UPSTREAM_ROLLOUTS_RAW1024,
            per_batch_6world_600frame_model_frames=dict(
                raw1024=600 * 6 * 12 * UPSTREAM_ROLLOUTS_RAW1024,
                plain992=corrected_b0_base,
            ),
            cohort_24scene_model_frames=dict(
                raw1024_upstream=4 * 600 * 6 * 12 * UPSTREAM_ROLLOUTS_RAW1024,
                plain992_upstream=4 * corrected_b0_base,
                CVaR_filter_original=48821760,
                CVaR_upstream_plus_filter_original=4 * corrected_b0_base + 48821760,
                CVaR_upstream_plus_filter_with_v3_terminal_reuse=4 * corrected_b0_base + 48821760 - 4 * b0_v3_saved,
            ),
            cvar_terminal_reuse_qualification_v1_b0_erratum=dict(
                all_3_variants_validation_evaluated_false=all(not v['evaluated_any'] for v in reuse_checks.values()),
                corrected_base_model_frames=corrected_b0_base,
                v1_v2_filter_model_frames=b0_v1_filter,
                v3_reuse_filter_model_frames=b0_v1_filter - b0_v3_saved,
                v3_saved_model_frames=b0_v3_saved,
                corrected_v1_v2_base_plus_filter_frames=corrected_b0_base_plus_filter,
                corrected_v3_base_plus_filter_frames=corrected_b0_base_plus_filter - b0_v3_saved,
                corrected_pct_of_base_plus_filter_saved=100.0 * b0_v3_saved / corrected_b0_base_plus_filter,
            ),
        ),
    )


def main():
    verify()
    verify_inventory(HEADROOM_CHECK)
    verify_inventory(HEADROOM_BATCH)
    verify_inventory(TERMINAL_REUSE)
    driver = read(HERE / 'driver_status.json')
    assert driver['terminal'] and not driver['active'] and not driver['not_run']

    rows = []
    tasks = {}
    for item in jobs():
        row, task, _ = inspect_job(item)
        assert row['program_complete'], item['name']
        rows.append(row)
        tasks[item['name']] = task

    pairs = []
    for b in range(4):
        group = [j for j in jobs() if j['index'] == b]
        assert len(group) == 6
        pair_inputs(group)
        raw = tasks[f'b{b}_raw']
        prefixes = []
        for mode in ('gated_hinge', 'gated_exact'):
            item = next(j for j in group if j['mode'] == mode)
            gate = load(output(item) / 'public_task_context.npz')['task_gate']
            assert gate.shape == (600, 6)
            command = load(folder(item) / 'execution.npz')['intended']
            baseline = load(folder(group[0]) / 'execution.npz')['intended']
            first = []
            for e in range(6):
                act = np.flatnonzero(gate[:, e])
                t = int(act[0]) if len(act) else 600
                np.testing.assert_array_equal(tasks[item['name']]['positions'][e, : t + 1], raw['positions'][e, : t + 1])
                np.testing.assert_array_equal(command[e, :t], baseline[e, :t])
                first.append(t)
            prefixes.append(dict(mode=mode, first_gate=first, pre_gate_states_and_issued_commands_exact=True))
        arrivals = {r['mode']: np.asarray(r['first_A_B_C'])[:, 2].tolist() for r in rows if r['index'] == b}
        pairs.append(
            dict(
                batch=b,
                complete=True,
                all600_geometry_and_physical_tapes_exact_across_all_6_arms=True,
                raw_and_gated_prefix=prefixes,
                first_C_frames=arrivals,
                mean_delta_vs_raw={
                    mode: float((np.asarray(arrivals[mode]) - np.asarray(arrivals['raw'])).mean()) for mode in MODES
                },
                mean_delta_vs_point_proj={
                    mode: float((np.asarray(arrivals[mode]) - np.asarray(arrivals['point_proj'])).mean())
                    for mode in ('point_proj', 'nominal', 'CVaR')
                },
            )
        )

    summary = {mode: summarize_mode([r for r in rows if r['mode'] == mode], mode) for mode in MODES}
    comparisons = {
        f'{a}_vs_{b}': compare_pair(rows, a, b)
        for a, b in (
            ('CVaR', 'nominal'),
            ('nominal', 'point_proj'),
            ('CVaR', 'point_proj'),
            ('point_proj', 'raw'),
            ('nominal', 'raw'),
            ('CVaR', 'raw'),
            ('CVaR', 'gated_hinge'),
            ('CVaR', 'gated_exact'),
        )
    }
    erratum = audit_48scene_and_erratum()
    write(HERE / 'erratum_48scene_and_plain992.json', erratum)

    status = dict(
        complete=True,
        rows=rows,
        pairs=pairs,
        summary=summary,
        comparisons=comparisons,
        erratum_48scene_and_plain992=erratum,
        post_run_analysis_note=dict(
            locked_analyse_py_error="KeyError: 'qp_solves' in analyse.py line 127 after all 8 batch jobs completed (0 extra simulation/model trajectories executed).",
            resolution="Left locked analyse.py and input_lock.json untouched; post_analyse.py parses QP/LP calls from r['iterations'][...]['solvers'] and uses solver.TOLERANCE=1e-6.",
        ),
        failed_or_not_run_programs=sum(not r['program_complete'] for r in rows),
        actor_replicates=1,
        scene_realizations=24,
        linked_completed_jobs=16,
        newly_executed_jobs=8,
        fresh_unit_tests=5,
        independent_actor_confirmation=False,
        equal_total_work=False,
        original_theory=False,
        independent_superiority=False,
        goal_achieved=False,
        goal_status='active',
        required_exec_sessions_running=False,
    )
    write(HERE / 'status.json', status)
    verify()
    print(dict(complete=True, summary=summary, comparisons=comparisons), flush=True)


if __name__ == '__main__':
    main()
