from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.strong_reference_seed_transfer_v1.common import HERE,JOBS,read,digest,own_hashes
from research.mission_clearance_reference_v1.metrics import evaluate


class ResultTests(unittest.TestCase):
    def test_both_fixed_jobs_terminal_and_sources_unchanged(self):
        launch=read(HERE/'launch_results.json')
        self.assertTrue(launch['complete'] and launch['successful'])
        self.assertEqual({r['job'] for r in launch['records']},set(JOBS))
        for r in launch['records']:
            self.assertEqual(r['returncode'],0)
            self.assertTrue(r['terminal'])
        for label,job in JOBS.items():
            folder=HERE/'runs'/label
            status=read(folder/'result.json')
            self.assertTrue(status['complete'])
            self.assertEqual(status['job'],job)
            self.assertEqual(status['root_calls'],600)
            self.assertEqual(read(folder/'job.json')['source_sha256'],own_hashes())

    def test_saved_metrics_recomputed_from_native_all_episodes(self):
        report=read(HERE/'evaluation.json')
        for label in JOBS:
            saved=report['jobs'][label]
            actual=evaluate(HERE/'runs'/label/'native_run/strongest_arm')[0]
            self.assertEqual(actual,saved['canonical'])
            self.assertEqual((actual['episodes'],actual['completed'],actual['native_contact_frames'],
                actual['literal_overlap_frames']),(48,48,0,0))
            self.assertTrue(saved['profile']['independently_reconstructed_threshold_events_exact'])

    def test_submillimeter_events_are_explicitly_uncertified_soft_recovery(self):
        audit=read(HERE/'near_contact_audit.json')
        self.assertTrue(audit['outcome_selected_diagnostic'])
        self.assertFalse(audit['theoretical_safety_or_superiority_claim'])
        self.assertEqual(sum(d['low_margin_counts']['0.001']['scene_frames']
            for d in audit['jobs'].values()),5)
        for label,d in audit['jobs'].items():
            self.assertGreater(d['minimum_padded_gap_m'],0)
            self.assertLess(d['minimum_padded_gap_m'],.001)
            statuses=d['low_margin_counts']['0.001']['contemporaneous_projection_statuses']
            self.assertEqual(set(statuses),{'soft_restoration_applied_uncertified'})
            self.assertFalse(d['adjacent_projection_rows'][-1]['restoration']['safety_certified'])

    def test_no_new_method_or_independent_superiority_and_input_hashes(self):
        report=read(HERE/'evaluation.json')
        self.assertTrue(report['complete'])
        for key in ('original_theory','independent_superiority','goal_achieved',
                    'new_method','fresh_confirmation_cohort'):
            self.assertFalse(report[key])
        self.assertTrue(report['actor_and_scene_changes_are_confounded'])
        for name,h in report['input_sha256'].items():self.assertEqual(digest(ROOT/name),h)


if __name__=='__main__':unittest.main()
