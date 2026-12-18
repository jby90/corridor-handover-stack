import shutil
from research.B_native_restoration_baseline_v1.common import HERE, ROOT, SOURCE, MODES, PARENTS, hashes, read, write, digest, verify_inventory, tests


if __name__ == '__main__':
    assert not (HERE / 'input_lock.json').exists()
    tests(HERE / 'tests.xml', 9)
    inventories = {name: verify_inventory(ROOT / 'research' / name) for name in PARENTS}
    assert all(inventories[name]['inventory_sha256'] == expected for name, expected in PARENTS.items())
    for mode in MODES:
        path = HERE / mode
        path.mkdir(exist_ok=False)
        shutil.copy2(SOURCE / 'tests.xml', path / 'tests.xml')
        assert digest(path / 'tests.xml') == digest(SOURCE / 'tests.xml')
    write(HERE / 'input_lock.json', dict(files=hashes(), parents=inventories,
        previous_goal_turn_classification='progress', original_theory=False,
        main_modes=MODES, public_information_only=True, GPU='RTX4090 physical0 sequential',
        full_task_development_reruns=12, unique_consumed_clusters=6))
