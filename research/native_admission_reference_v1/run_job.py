import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import sys
import numpy as np

from research.native_admission_reference_v1.common import HERE, ROOT, JOBS, hashes, assert_lock, actor_record, read


if __name__ == '__main__':
    name = sys.argv[1]
    assert name in JOBS
    assert_lock()
    from research.capture_full_mission_reference_v1 import run_job as inherited
    from research.capture_full_mission_reference_v1 import controller as factory
    from research.native_admission_reference_v1 import controller
    changes = dict(HERE=HERE, ROOT=ROOT, JOBS=JOBS, hashes=hashes,
        assert_lock=assert_lock, actor_record=actor_record, read=read)
    saved = {k: getattr(inherited, k) for k in changes}
    original = factory.Proposal
    try:
        for k, value in changes.items():
            setattr(inherited, k, value)
        controller.ADMISSION_ENABLED = name == 'admitted'
        factory.Proposal = controller.Proposal
        inherited.main()
    finally:
        for wrapper in factory.CREATED:
            folder = HERE / 'runs' / name / 'runs/raw'
            folder.mkdir(parents=True, exist_ok=True)
            for label, rows in (('admission', wrapper.signal.admission_records), ('actual_qp_parameters', wrapper.delegate.rows)):
                if rows:
                    np.savez_compressed(folder / (label+'.npz'), **{k:np.stack([r[k] for r in rows]) for k in rows[0]})
        factory.Proposal = original
        for k, value in saved.items():
            setattr(inherited, k, value)
    assert_lock()
