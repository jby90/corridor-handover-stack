from pathlib import Path
from research.optimizer_dose_native_v1 import common as source
from research.stopped_event_checkpoint_v1.seal import read, write, digest, verify_inventory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCE = source.native(8)
RUN = HERE/'attempt1'


def hashes():
    paths = list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md', source.HERE/'inventory.json']
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def verify():
    source.verify()
    source.gate()
    assert read(HERE/'input_lock.json')['files'] == hashes()


def native(mode=None):
    return RUN/'source_reproduced/runs/neither'


if __name__ == '__main__':
    import numpy as np
    assert not (HERE/'input_lock.json').exists()
    source.verify()
    source.gate()
    inventory = verify_inventory(source.HERE)
    task_path = next((REFERENCE/'native_run/strongest_arm').glob('task_preserving*.npz'))
    with np.load(task_path) as task:
        roots = [int(np.flatnonzero(task['stage_before'][0] == s)[0]) for s in (1, 2)]
    write(HERE/'input_lock.json', dict(files=hashes(), roots=roots,
        root_rule='scene0 first stage_before B and C; no outcome selection',
        source_inventory=inventory, root_selection_task_sha256=digest(task_path),
        full_suffix_then_repeat8=True, conditional_sampling=False,
        previous_goal_turn_classification='progress', original_theory=False,
        goal_status='active'))
    print(dict(locked=True, roots=roots), flush=True)
