import numpy as np
from research.native_24scene_mechanism_ablation_v1.common import (
    NEW_SCENE_CHECK,
    MODES,
    NEW_MODES,
    UPSTREAM_ROLLOUTS_RAW1024,
    UPSTREAM_ROLLOUTS_PLAIN992,
    jobs,
    new_jobs,
    linked,
    output,
    read,
    pair_inputs,
    verify_plain992_no_validation,
)
from research.fresh_scenario_control_reference_v1.controller import work as controller_work
from research.cvar_mechanism_ablation_v1.run import nominal_view


def test_plain992_budget_and_validation_false():
    w992 = controller_work(992, False)
    assert w992['control_sample_rollouts'] == 992 * 4
    assert w992['refinement_forward_only_rollouts'] == 13 * 4
    assert w992['refinement_gradient_rollouts'] == 8 * 4
    assert w992['validation_rollouts'] == 0
    total_992 = (
        w992['control_sample_rollouts']
        + w992['refinement_forward_only_rollouts']
        + w992['refinement_gradient_rollouts']
        + w992['validation_rollouts']
    )
    assert total_992 == UPSTREAM_ROLLOUTS_PLAIN992 == 4052
    assert UPSTREAM_ROLLOUTS_RAW1024 == 4180
    for item in jobs():
        if linked(item) and item['mode'] == 'CVaR':
            audit = verify_plain992_no_validation(output(item))
            assert not audit['evaluated_any'] and audit['evaluated_true_count'] == 0


def test_48scene_baseline_and_validation_audit():
    status48 = read(NEW_SCENE_CHECK / 'status.json')
    rows = status48['rows']
    assert len(rows) == 16
    for r in rows:
        audit = verify_plain992_no_validation(NEW_SCENE_CHECK / 'runs' / r['name'])
        assert not audit['evaluated_any']
    cvar_rows = [r for r in rows if r['mode'] == 'CVaR']
    nom_rows = [r for r in rows if r['mode'] == 'nominal']
    c_cvar = np.asarray([r['first_A_B_C'][e][2] for r in cvar_rows for e in range(6)], dtype=np.float64)
    c_nom = np.asarray([r['first_A_B_C'][e][2] for r in nom_rows for e in range(6)], dtype=np.float64)
    diff = c_cvar - c_nom
    assert np.isclose(c_nom.mean(), 303.9583333333333)
    assert np.isclose(c_cvar.mean(), 303.2291666666667)
    assert int((diff < 0).sum()) == 16
    assert int((diff == 0).sum()) == 12
    assert int((diff > 0).sum()) == 20
    assert sum(sum(v > 0 for v in r['force_contact_frames']) for r in nom_rows) == 7
    assert sum(sum(r['force_contact_frames']) for r in nom_rows) == 16
    assert sum(sum(v > 0 for v in r['overlap_frames']) for r in nom_rows) == 2
    assert sum(sum(r['overlap_frames']) for r in nom_rows) == 5
    assert sum(sum(r['force_contact_frames']) for r in cvar_rows) == 0
    assert sum(sum(r['overlap_frames']) for r in cvar_rows) == 0


def test_jobs_and_linked_pairing():
    all_items = jobs()
    assert len(all_items) == 24
    assert len(new_jobs()) == 8
    assert len([j for j in all_items if linked(j)]) == 16
    for b in range(4):
        batch_new = [j for j in new_jobs() if j['index'] == b]
        assert {j['mode'] for j in batch_new} == set(NEW_MODES)
        assert {j['gpu'] for j in batch_new} == {0, 1}
        batch_linked = [j for j in all_items if linked(j) and j['index'] == b]
        assert len(batch_linked) == 4
        assert pair_inputs(batch_linked)


def test_nominal_view_zeroes_hold_and_sigma():
    dummy = dict(
        positions=np.ones((6, 5, 2), dtype=np.float32),
        hold_probability=np.full((6, 5), 0.15, dtype=np.float32),
        sigma=np.full((6, 5), 0.04, dtype=np.float32),
    )
    nv = nominal_view(dummy)
    assert np.all(nv['hold_probability'] == 0.0)
    assert np.all(nv['sigma'] == 0.0)
    assert np.all(dummy['hold_probability'] == 0.15)
    assert np.all(dummy['sigma'] == 0.04)


def test_point_proj_vs_nominal_routing_contract():
    assert MODES == ('raw', 'gated_hinge', 'gated_exact', 'point_proj', 'nominal', 'CVaR')
    assert NEW_MODES == ('point_proj', 'nominal')
    assert 4 * 600 * 6 * 12 * UPSTREAM_ROLLOUTS_PLAIN992 == 700185600
    assert 4 * 600 * 6 * 12 * UPSTREAM_ROLLOUTS_RAW1024 == 722304000
