from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.strong_reference_seed_transfer_v1.analysis.profile import canonical_templates,attribution
from research.mission_clearance_reference_v1.metrics import evaluate,active_mask


class ProfileTests(unittest.TestCase):
    def test_templates_centered_not_deformed_reference(self):
        t=canonical_templates()
        self.assertEqual(t.shape,(3,5,2))
        np.testing.assert_allclose(t.mean(1),0,atol=1e-8)
        np.testing.assert_allclose(t[1,:,0],0,atol=0)
        np.testing.assert_allclose(t[1,:,1],[-.36,-.18,0,.18,.36],atol=2e-8)

    def test_all_frozen_frames_reconstruct_original_events(self):
        current=evaluate(ROOT/'research/projection_cost_contract_v1/runs/mppi/native_run/strongest_arm')
        active=active_mask(current[1]['complete'])[2]
        result=attribution(current[1],current[2],active)
        self.assertTrue(result['original_events_exact'])
        self.assertTrue(result['independently_reconstructed_threshold_events_exact'])
        self.assertEqual([result['stages'][str(k)]['total_scene_frames'] for k in range(3)],
            [2687,8987,3295])
        self.assertEqual(result['stages']['1']['goal_ready_shape_not_frames'],734)
        self.assertTrue(result['descriptive_not_causal'])
        self.assertTrue(result['effort_is_not_an_achievable_time_bound'])
        self.assertLess(result['max_reconstructed_exact_error'],3e-7)


if __name__=='__main__':unittest.main()
