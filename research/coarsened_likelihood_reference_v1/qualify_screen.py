"""Retain original empty-stat warnings; qualify an explicit-null companion."""
import json
import math
from research.multi_frame_risk_reference_v1.screen import write, digest
from research.coarsened_likelihood_reference_v1.screen import HERE


def main():
    output = HERE/'screen_qualified.json'
    assert not output.exists()
    source = HERE/'screen_results.json'
    data = json.loads(source.read_text(encoding='utf-8'))
    corrected = []
    for label, cohort in data['cohorts'].items():
        for row in cohort['fixed_roots']:
            for key, value in list(row.items()):
                if isinstance(value, float) and not math.isfinite(value):
                    assert row['valid_precontact_episodes'] == 0
                    row[key] = None
                    corrected.append(dict(cohort=label, root=row['root'], field=key))
    assert len(corrected) == 8
    data['qualification'] = dict(source_sha256=digest(source), original_file_and_warnings_retained=True,
                                 empty_statistics_represented_by_null=True, corrected_fields=corrected,
                                 no_producer_or_nonempty_statistic_changed=True)
    json.dumps(data, allow_nan=False)
    write(output, data)
    print(dict(qualified=True, empty_statistics_corrected=len(corrected)), flush=True)


if __name__ == '__main__':
    main()
