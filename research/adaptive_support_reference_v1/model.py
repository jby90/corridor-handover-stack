"""Standard threshold-directed support expansion with complete branch coverage."""
import heapq
import numpy as np


def tail_support(row, covariances):
    squared = np.einsum('i,kij,j->k', row, covariances, row)
    if not np.isfinite(squared).all() or squared.min() < -1e-12:
        raise ValueError('Invalid ideal tail support')
    return float(np.sqrt(np.maximum(0., squared)).min())


def search(row, matrices, noise_map, noise, covariances, target, *, max_nodes=100001, max_depth=40):
    matrices, row = np.asarray(matrices), np.asarray(row, dtype=float)
    if len(matrices) != 14 or noise < 0 or max_nodes < 1 or max_depth < 0:
        raise ValueError('Invalid complete-mode query or budget')
    rows, costs, depths = [row.copy()], [0.], [0]
    parents, modes, expanded = [-1], [-1], [False]
    uppers = [tail_support(row, covariances)]
    heap = [(-uppers[0], 0)]
    reason = 'threshold'
    while -heap[0][0] > target:
        _, index = heap[0]
        if depths[index] >= max_depth:
            reason = 'depth_cap'
            break
        if len(rows)+14 > max_nodes:
            reason = 'node_cap'
            break
        heapq.heappop(heap)
        expanded[index] = True
        cost = costs[index]+noise*abs(rows[index]@noise_map)
        for mode, matrix in enumerate(matrices):
            child = rows[index]@matrix
            upper = float(cost+tail_support(child, covariances))
            child_index = len(rows)
            rows.append(child)
            costs.append(float(cost))
            depths.append(depths[index]+1)
            parents.append(index)
            modes.append(mode)
            expanded.append(False)
            uppers.append(upper)
            heapq.heappush(heap, (-upper, child_index))
    frontier = np.array(sorted(index for _, index in heap), dtype=np.int64)
    arrays = dict(rows=np.stack(rows), costs=np.array(costs), depths=np.array(depths),
        parents=np.array(parents), modes=np.array(modes), expanded=np.array(expanded),
        uppers=np.array(uppers), frontier=frontier)
    summary = dict(reason=reason, generated_nodes=len(rows), expanded_nodes=sum(expanded),
        frontier_nodes=len(heap), deepest_generated=max(depths), target=float(target),
        upper=float(-heap[0][0]), numerical_threshold_passed=bool(-heap[0][0] <= target),
        maximum_prefix_cost=float(max(costs)), no_branch_omitted=True)
    return summary, arrays


def verify_tree(tree, row, matrices, noise_map, noise, covariances, target):
    """Reconstruct the finite covering cut, independently of the heap decisions."""
    rows, parents, modes = tree['rows'], tree['parents'], tree['modes']
    count = len(rows)
    assert parents[0] == modes[0] == -1
    np.testing.assert_array_equal(rows[0], row)
    assert tree['costs'][0] == 0. and tree['depths'][0] == 0
    children = [[] for _ in range(count)]
    for index in range(1, count):
        parent, mode = int(parents[index]), int(modes[index])
        assert 0 <= parent < index and 0 <= mode < 14
        assert tree['depths'][index] == tree['depths'][parent]+1
        np.testing.assert_allclose(rows[index], rows[parent]@matrices[mode], atol=1e-12, rtol=1e-12)
        expected = tree['costs'][parent]+noise*abs(rows[parent]@noise_map)
        np.testing.assert_allclose(tree['costs'][index], expected, atol=1e-12, rtol=1e-12)
        children[parent].append(mode)
    for index, entries in enumerate(children):
        assert sorted(entries) == (list(range(14)) if tree['expanded'][index] else [])
    # Direct batched quadratic forms, not the search's per-node support helper.
    squared = np.einsum('bi,kij,bj->bk', rows, covariances, rows)
    assert squared.min() >= -1e-12
    upper = tree['costs']+np.sqrt(np.maximum(0., squared)).min(1)
    np.testing.assert_allclose(upper, tree['uppers'], atol=1e-11, rtol=1e-11)
    leaves = np.flatnonzero(~tree['expanded'])
    np.testing.assert_array_equal(leaves, tree['frontier'])
    assert len(leaves) == 1+13*int(tree['expanded'].sum())
    actual = float(upper[leaves].max())
    return dict(complete=True, nodes_reconstructed=count, all_fourteen_children_checked=True,
        frontier_exactly_all_unexpanded_nodes=True, upper=actual,
        numerical_threshold_passed=bool(actual <= target), formal_outward_rounding=False)
