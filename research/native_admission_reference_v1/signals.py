import numpy as np

from research.shared_public_model_reference_v1.signals import PublicSignal
from research.startup_mode_attribution_v1.attribution import point_admitted
from research.startup_mode_attribution_v1.analysis.admission import constrained_point


def replacement_mask(gains, delays, retained, healthy_possible, edges, inconsistent):
    admitted = point_admitted(gains, delays, retained, healthy_possible, edges)
    return (~healthy_possible & (retained.any(-1).sum(-1) > 1)
            & ~admitted & ~inconsistent[:, None])


class AdmissionSignal(PublicSignal):
    def __init__(self, *args, admission_enabled=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.admission_enabled = admission_enabled
        self.admission_records = []

    def transform(self, context):
        output = super().transform(context)
        observer = self.observer
        retained, healthy = ~observer.rejected, observer.healthy_possible
        eligible = replacement_mask(output['gains'], output['delays'], retained,
            healthy, observer.edges, self.records[-1]['inconsistent'])
        changed = eligible & self.admission_enabled
        gains, delays = output['gains'].copy(), output['delays'].copy()
        if changed.any():
            new_g, new_d, _ = constrained_point(observer.suu[changed], observer.suf[changed],
                retained[changed], observer.edges)
            gains[changed], delays[changed] = new_g, new_d
        admitted = point_admitted(gains, delays, retained, healthy, observer.edges)
        assert admitted[changed].all()
        self.admission_records.append(dict(eligible=eligible.copy(), changed=changed.copy(),
            baseline_gains=output['gains'].copy(), baseline_delays=output['delays'].copy(),
            gains=gains.copy(), delays=delays.copy(), admitted=admitted.copy()))
        if self.admission_enabled:
            output = dict(output, gains=gains, delays=delays)
            self.latest = output
            self.records[-1]['gains'] = gains.copy()
            self.records[-1]['delays'] = delays.copy()
        return output
