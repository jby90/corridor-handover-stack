from pathlib import Path
from research.stopped_event_checkpoint_v1.seal import ROOT, read, write, digest, verify_inventory
from research.strong_reference_seed_transfer_v1.common import actor_record


HERE = Path(__file__).resolve().parent
OLD = ROOT / 'research/projection_cost_contract_v1/runs/mppi'
JOBS = {name: dict(id=name, actor='actor_seed22', scene_seed=10429173,
    fault_seed=20429173, episodes=48, horizon=600, DASR_enabled=False,
    prediction_horizon=12, physical_gpu=gpu)
    for name, gpu in (('raw1024', 0), ('plain992', 1), ('validated992', 0))}


def hashes():
    from research.fresh_strong_reference_diagnostic_v1.common import source_paths
    paths = list(HERE.glob('*.py')) + [HERE / 'PROTOCOL.md'] + source_paths()
    paths += [ROOT / 'research' / p for p in (
        'refinement_graph_reference_v1/graph.py', 'refinement_graph_reference_v1/graph_device.py',
        'mppi_execution_reference_v1/model.py', 'mppi_execution_reference_v1/controller.py',
        'mppi_transfer_reference_v1/common.py', 'mppi_transfer_reference_v1/adapter.py',
        'inner_scenario_generalization_v1/model.py', 'inner_scenario_generalization_v1/common.py',
        'inner_scenario_generalization_v1/analysis/fresh_control.py',
        'inner_scenario_generalization_v1/inventory.json')]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def assert_lock():
    lock = read(HERE / 'input_lock.json')
    assert lock['jobs'] == JOBS and lock['files'] == hashes()
    from research.gradient_mpc_reference_v1.common import history, source_gate
    history(); source_gate()
    actor_record('actor_seed22')
    return lock
