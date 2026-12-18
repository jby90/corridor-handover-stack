from pathlib import Path

from research.native_admission_reference_v1.common import HERE, ROOT, assert_lock, read, write, digest

EXTENSION = Path(__file__).resolve().parent


def hashes():
    paths = list(EXTENSION.glob('*.py')) + [EXTENSION / 'PROTOCOL.md', HERE / 'input_lock.json']
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def verify():
    assert_lock()
    assert read(EXTENSION / 'input_lock.json') == hashes()


if __name__ == '__main__':
    assert not (EXTENSION / 'input_lock.json').exists()
    assert_lock()
    write(EXTENSION / 'input_lock.json', hashes())
    print(dict(integration_locked=True), flush=True)
