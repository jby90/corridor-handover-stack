import numpy as np


def routing_audit(folder, factors, execution, load):
    U, M = factors
    readers = load(folder/'phase_parameter_reads.npz')
    prediction = load(folder/'prediction_parameters.npz')
    signal = load(folder/'model_signals.npz')
    qp = load(folder/'actual_qp_parameters.npz')
    tube = load(folder/'tube_availability.npz')
    times = np.repeat(np.arange(600)[:, None], 6, 1)
    np.testing.assert_array_equal(prediction['frame'], times)
    np.testing.assert_array_equal(prediction['informed'], np.full((600, 6), M))
    outer_by_frame = {}
    for i, frame in enumerate(readers['frame'][:, 0]):
        phase = int(readers['phase'][i, 0])
        assert phase in (0, 1)
        np.testing.assert_array_equal(readers['phase'][i], np.full(6, phase))
        informed = U and phase == 0
        np.testing.assert_array_equal(readers['informed'][i], np.full(6, informed))
        for key in ('gains', 'delays'):
            expected = execution[key][:, frame] if informed else readers['estimated_'+key][i]
            np.testing.assert_array_equal(readers['selected_'+key][i], expected)
        if phase == 1:
            assert frame not in outer_by_frame
            outer_by_frame[int(frame)] = i
    assert set(outer_by_frame) == set(range(600))
    assert set(readers['frame'][readers['phase'][:, 0] == 0, 0]) == set(range(600))
    for frame in range(600):
        row = outer_by_frame[frame]
        for key in ('gains', 'delays'):
            np.testing.assert_array_equal(prediction['outer_context_'+key][frame], readers['estimated_'+key][row])
    for key in ('gains', 'delays', 'hold_probability', 'sigma'):
        np.testing.assert_array_equal(signal[key], prediction[key])
        if not M:
            np.testing.assert_array_equal(prediction[key], prediction['before_'+key])
        else:
            if key in ('gains', 'delays'):
                expected = execution[key].transpose(1, 0, 2)
            else:
                failed = execution['gains'].transpose(1, 0, 2) < 1
                expected = np.where(failed, .15 if key == 'hold_probability' else .04, 0.).astype(signal[key].dtype)
            np.testing.assert_array_equal(signal[key], expected)
    for key in ('gains', 'delays'):
        np.testing.assert_array_equal(signal[key], qp[key])
    assert (qp['parameter_reads'] > 0).all()
    assert set(tube['frame'][:, 0]) == set(range(600))
    np.testing.assert_array_equal(tube['identification_before'], tube['identification_restored'])
    np.testing.assert_array_equal(tube['informed'], np.full_like(tube['informed'], U))
    np.testing.assert_array_equal(tube['availability_used'],
        np.ones_like(tube['availability_used']) if U else tube['identification_before'])
    if (folder/'PRIVATE_current_parameters.npz').exists():
        records = load(folder/'PRIVATE_current_parameters.npz')
        for i, frame in enumerate(records['frame'][:, 0]):
            site = int(records['site'][i, 0])
            assert (site == 0 and U) or (site == 1 and M)
            for key in ('gains', 'delays'):
                np.testing.assert_array_equal(records[key][i], execution[key][:, frame])
    else:
        assert not U and not M
    return dict(all600_layer_routing_exact=True, outer_reader_never_privileged=True,
                actual_MPC_QP_binding_exact=True, original_identification_restored=True)
