from research.handoff_preview_reference_v1.common import HERE, JOBS, assert_lock


if __name__ == '__main__':
    from research.capture_full_mission_reference_v1 import evaluate as inherited
    saved = dict(HERE=inherited.HERE, JOBS=inherited.JOBS, assert_lock=inherited.assert_lock)
    try:
        inherited.HERE, inherited.JOBS, inherited.assert_lock = HERE, JOBS, assert_lock
        inherited.main()
    finally:
        for key, value in saved.items():
            setattr(inherited, key, value)
