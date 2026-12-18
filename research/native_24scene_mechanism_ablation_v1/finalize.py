from research.native_24scene_mechanism_ablation_v1.common import HERE, read, verify
from research.stopped_event_checkpoint_v1.seal import seal, verify_inventory, tests


def main():
    verify()
    tests(HERE / 'tests.xml', 5)
    tests(HERE / 'final_tests.xml', 4)
    status = read(HERE / 'status.json')
    assert status['complete'] and status['failed_or_not_run_programs'] == 0
    assert (HERE / 'REPORT_zh.md').exists()
    sealed = seal(HERE)
    verified = verify_inventory(HERE)
    assert sealed == verified
    print(dict(sealed=sealed), flush=True)


if __name__ == '__main__':
    main()
