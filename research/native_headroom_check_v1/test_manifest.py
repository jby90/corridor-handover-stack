from research.native_headroom_check_v1.common import jobs,MODES


def test_four_full_methods_for_each_fixed_batch():
    for b in range(4):
        group=[x for x in jobs() if x['index']==b]
        assert tuple(x['mode'] for x in group)==MODES
        assert len({x['scene_seed'] for x in group})==len({x['fault_seed'] for x in group})==1


def test_gpu_and_identity_balanced_without_replacement():
    all_jobs=jobs()
    assert len(all_jobs)==len({x['name'] for x in all_jobs})==16
    assert sum(x['gpu']==0 for x in all_jobs)==sum(x['gpu']==1 for x in all_jobs)==8


def test_scene_and_fault_seeds_have_four_predeclared_distinct_pairs():
    assert {(x['scene_seed'],x['fault_seed']) for x in jobs()}=={
        (827530901+i,927530901+i) for i in range(4)}
