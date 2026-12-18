from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def scoped_projector(module, scenario, root, replacement):
    if scenario is not root or replacement is None:
        yield False
        return
    if scenario.safety_filter_mode != 'cbf':
        raise ValueError('Only the original root CBF may be replaced')
    with patch.object(module, 'project_cbf_forces', replacement):
        yield True
