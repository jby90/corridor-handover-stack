from pathlib import Path
from research.stopped_event_checkpoint_v1.seal import read, write, digest, verify_inventory, tests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'research/parameter_information_routing_v1'
MODES = ('source_reproduced', 'restoration')
PARENTS = {
    'parameter_information_routing_v1': 'ad55ba42e5acdb6e9821a56a58f54095f930b601c0cc93525d22ce70d01742d4',
    'barrier_prior_checkpoint_v1': 'de9173fb7751386e0a7847058acf10c48d263034ae321035643b43142651e625',
    'B_ordinary_restoration_audit_v1': '96d0174df86e3686b8e7eae258246d3eb5a6869cc2715a0162e899202b646ae4',
    'B_restoration_solver_diagnostic_v1': 'ecbc2a73bc602c044ab30edd59c9ec90edf286e23395a1caad5271a7f6bae5f4'}


def native(mode):
    return HERE / mode / 'runs/neither'


def hashes():
    paths = list(HERE.glob('*.py')) + [HERE / 'PROTOCOL.md', HERE / 'tests.xml',
        SOURCE / 'run.py', ROOT / 'src/tcfm_mappo/safety.py', ROOT / 'src/tcfm_mappo/scenario.py',
        ROOT / 'research/B_upstream_projection_audit_v1/convex.py',
        ROOT / 'research/B_restoration_solver_diagnostic_v1/solver.py',
        ROOT / 'research/B_ordinary_restoration_audit_v1/restoration.py']
    paths += [ROOT / 'research' / name / 'inventory.json' for name in PARENTS]
    paths += [HERE / mode / 'tests.xml' for mode in MODES]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def verify():
    assert read(HERE / 'input_lock.json')['files'] == hashes()


def gate():
    result = read(HERE / 'source_gate.json')
    assert result['passed']
    for path, expected in result['files'].items():
        assert digest(HERE / path) == expected
