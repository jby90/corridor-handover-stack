from pathlib import Path
import sys
import hashlib
import json


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
SOURCE = ROOT / 'research/projection_cost_contract_v1'
ARM = SOURCE / 'runs/mppi/native_run/strongest_arm'
PAYLOAD = SOURCE / 'model_payloads.npz'
TASK = next(ARM.glob('task_preserving*.npz'), None)
ROOTS = (60, 120, 180, 240, 300)
SEEDS = (2026110411, 2026120411)
REPLICAS = 512
CHUNK = 128
MATERIAL = .01
NAMES = ('selected', 'shifted', 'nominal', 'zero')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_inputs():
    paths = list(HERE.glob('*.py')) + [HERE / 'PROTOCOL.md', PAYLOAD, TASK,
        SOURCE / 'audit_arrays.npz', SOURCE / 'stage_audit.json',
        ROOT / 'research/mppi_execution_reference_v1/model.py',
        ROOT / 'research/mppi_solver_diagnostic_v1/model.py',
        ROOT / 'research/gradient_mpc_reference_v1/controller.py',
        ROOT / 'research/delayed_replay_body_gate_v1/inventory.json']
    locked = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    write(HERE / 'input_lock.json', locked)
    return locked


def assert_lock():
    for relative, expected in read(HERE / 'input_lock.json').items():
        assert digest(ROOT / relative) == expected, relative
