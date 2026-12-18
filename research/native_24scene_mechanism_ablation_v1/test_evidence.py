import numpy as np
from research.native_24scene_mechanism_ablation_v1.common import (
    HERE,
    MODES,
    UPSTREAM_ROLLOUTS_RAW1024,
    UPSTREAM_ROLLOUTS_PLAIN992,
    jobs,
    linked,
    output,
    read,
    verify,
    pair_inputs,
    verify_plain992_no_validation,
)


def test_input_lock_and_driver_complete():
    verify()
    driver = read(HERE / 'driver_status.json')
    assert driver['terminal'] and not driver['active'] and not driver['not_run']
    assert driver['smoke_pair_inputs_exact']
    assert len(driver['finished']) == 24
    assert all(x['complete'] for x in driver['finished'])


def test_all_6_arms_paired_and_validated():
    for b in range(4):
        group = [j for j in jobs() if j['index'] == b]
        assert len(group) == 6
        assert pair_inputs(group)
    for item in jobs():
        assert read(output(item) / 'result.json')['complete']
        if item['mode'] in ('point_proj', 'nominal', 'CVaR'):
            audit = verify_plain992_no_validation(output(item))
            assert not audit['evaluated_any']
            assert audit['upstream_rollouts_per_world_root'] == UPSTREAM_ROLLOUTS_PLAIN992 == 4052


def test_status_and_cost_accounting():
    status = read(HERE / 'status.json')
    assert status['complete'] and status['failed_or_not_run_programs'] == 0
    summary = status['summary']
    assert set(summary) == set(MODES)
    for mode in ('raw', 'gated_hinge', 'gated_exact'):
        s = summary[mode]
        assert s['completed'] == 24
        assert s['upstream_rollouts_per_world_root'] == UPSTREAM_ROLLOUTS_RAW1024 == 4180
        assert s['base_model_frame_work'] == 722304000
        assert s['extra_filter_frame_work'] == 0
    for mode in ('point_proj', 'nominal', 'CVaR'):
        s = summary[mode]
        assert s['completed'] == 24
        assert s['upstream_rollouts_per_world_root'] == UPSTREAM_ROLLOUTS_PLAIN992 == 4052
        assert s['validation_rollouts_per_world_root'] == 0
        assert s['base_model_frame_work'] == 700185600
    assert summary['point_proj']['contact_worlds'] == 0 and summary['point_proj']['contact_frames'] == 0
    assert summary['point_proj']['overlap_worlds'] == 0 and summary['point_proj']['overlap_frames'] == 0
    assert summary['point_proj']['extra_filter_frame_work'] == 0
    assert summary['nominal']['contact_worlds'] == 3 and summary['nominal']['contact_frames'] == 7
    assert summary['nominal']['overlap_worlds'] == 1 and summary['nominal']['overlap_frames'] == 1
    assert summary['nominal']['extra_filter_frame_work'] == 36827136
    assert summary['nominal']['reference_single_copy_filter_frames'] == 36827136 // 64 == 575424
    assert summary['CVaR']['contact_worlds'] == 0 and summary['CVaR']['contact_frames'] == 0
    assert summary['CVaR']['overlap_worlds'] == 0 and summary['CVaR']['overlap_frames'] == 0
    assert summary['CVaR']['extra_filter_frame_work'] == 48821760
    assert summary['CVaR']['total_prediction_model_frames'] == 749007360


def test_erratum_and_comparisons():
    err = read(HERE / 'erratum_48scene_and_plain992.json')
    c48 = err['cvar_new_scene_check_48scenes']
    assert c48['all_16_jobs_validation_evaluated_false']
    assert c48['nominal']['completed'] == 48 and c48['CVaR']['completed'] == 48
    assert c48['nominal']['contact_scenes'] == 7 and c48['nominal']['contact_frames'] == 16
    assert c48['nominal']['overlap_scenes'] == 2 and c48['nominal']['overlap_frames'] == 5
    assert c48['CVaR']['contact_scenes'] == 0 and c48['CVaR']['overlap_scenes'] == 0
    comp48 = c48['paired_completion_comparison']
    assert comp48['faster_count'] == 16 and comp48['tied_count'] == 12 and comp48['slower_count'] == 20
    assert np.isclose(comp48['mean_delta_C_frames'], -0.7291666666666666)
    assert np.isclose(comp48['mean_delta_leaving_out_most_favorable_frames'], 0.2978723404255319)
    b0_err = err['external_erratum_plain992_upstream_budget']['cvar_terminal_reuse_qualification_v1_b0_erratum']
    assert b0_err['all_3_variants_validation_evaluated_false']
    assert b0_err['corrected_v1_v2_base_plus_filter_frames'] == 187008768
    assert np.isclose(b0_err['corrected_pct_of_base_plus_filter_saved'], 1.478433353456454)
