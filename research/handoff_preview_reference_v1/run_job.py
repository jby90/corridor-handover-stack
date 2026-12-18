import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
from research.handoff_preview_reference_v1.common import HERE, ROOT, JOBS, hashes, assert_lock, actor_record, read


if __name__ == '__main__':
    from research.capture_full_mission_reference_v1 import run_job as inherited
    from research.capture_full_mission_reference_v1 import controller as factory
    from research.handoff_preview_reference_v1.controller import Proposal
    changes = dict(HERE=HERE, ROOT=ROOT, JOBS=JOBS, hashes=hashes,
        assert_lock=assert_lock, actor_record=actor_record, read=read)
    saved = {k: getattr(inherited, k) for k in changes}
    original = factory.Proposal
    try:
        for k, value in changes.items():
            setattr(inherited, k, value)
        factory.Proposal = Proposal
        inherited.main()
    finally:
        factory.Proposal = original
        for k, value in saved.items():
            setattr(inherited, k, value)
