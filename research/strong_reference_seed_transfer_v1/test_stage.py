import importlib.util
from pathlib import Path
import unittest
import numpy as np
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('seed_transfer_common',HERE/'common.py')
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)


class TransferTests(unittest.TestCase):
    def test_fixed_original_job_scope(self):
        self.assertEqual(set(common.JOBS),{'actor_seed33','actor_seed11'})
        for job in common.JOBS.values():
            self.assertEqual((job['episodes'],job['horizon'],job['DASR_enabled']),(48,600,False))
        self.assertEqual({j['physical_gpu'] for j in common.JOBS.values()},{0,1})

    def test_matches_existing_nonfailed_selected_cohorts(self):
        old=common.read(common.ROOT/'research/mission_external_reference_v1/manifest.json')
        for label,job in common.JOBS.items():
            record=next(j for j in old['jobs'] if j['id']==label+'_off')
            for key in ('actor','scene_seed','fault_seed','episodes','horizon','DASR_enabled'):
                self.assertEqual(record[key],job[key])

    def test_actor_hashes(self):
        for label in common.JOBS:
            self.assertEqual(common.actor_record(label)['label'],label)

    def test_standard_hyperparameters(self):
        from research.mppi_transfer_reference_v1.common import selected_config
        c=selected_config()
        self.assertEqual((c.horizon,c.samples,c.replicas,c.seed,c.temperature),(12,1024,4,917501,.01))

    def test_failures_are_capped_not_dropped(self):
        from research.mission_clearance_reference_v1.metrics import active_mask
        done,first,active=active_mask(np.array([[False,True,False],[False,False,False]]))
        np.testing.assert_array_equal(done,[True,False])
        np.testing.assert_array_equal(first,[2,3])
        np.testing.assert_array_equal(active,[[True,True,False],[True,True,True]])


if __name__=='__main__':unittest.main()
