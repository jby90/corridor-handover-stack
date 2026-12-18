"""Optional external-process correction of the existing approximate projection."""

import ast
import inspect
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from . import active_scan


def captured_sensing_filter():
    tree = ast.parse(inspect.getsource(active_scan.filter_sensing_forces))
    function = tree.body[0]
    function.name = "captured_filter"
    assert isinstance(function.body[-1], ast.Return)
    function.body[-1].value = ast.Tuple(elts=[ast.Name(id=x, ctx=ast.Load()) for x in
                                            ("force", "residual", "normals", "bounds")], ctx=ast.Load())
    namespace = dict(active_scan.__dict__)
    exec(compile(ast.fix_missing_locations(tree), "<captured sensing return>", "exec"), namespace)
    return namespace["captured_filter"]


class QPWorker:
    def __init__(self, root):
        self.root = Path(root)
        self.records = []
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")
        start = time.perf_counter()
        self.process = subprocess.Popen([str(self.root / ".venv-dgppo/Scripts/python.exe"),
                                         str(self.root / "scripts/qp_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.runtime = json.loads(self.process.stdout.readline())
        assert self.runtime["ready"]
        self.startup_ms = (time.perf_counter() - start) * 1000

    def correct(self, force, normals, bounds, active):
        result = force.clone()
        for e in range(force.shape[0]):
            matrix = normals[e, active[e]].reshape(-1, force.shape[1] * 2)
            vector = bounds[e, active[e]]
            before = torch.relu(vector - matrix @ force[e].flatten()).max()
            if before <= 1e-5:
                continue
            request = {"id": len(self.records), "a": matrix.double().numpy().tolist(),
                       "b": vector.double().numpy().tolist(), "u0": force[e].flatten().double().numpy().tolist()}
            start = time.perf_counter()
            self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            self.process.stdin.flush()
            answer = json.loads(self.process.stdout.readline())
            elapsed = (time.perf_counter() - start) * 1000
            assert answer["id"] == request["id"]
            if answer["status"] == "error":
                raise RuntimeError(answer["message"])
            output = torch.tensor(answer["control"], dtype=force.dtype).reshape_as(force[e])
            assert torch.isfinite(output).all() and output.abs().max() <= 1 + 1e-7
            after = float(torch.relu(vector - matrix @ output.flatten()).max())
            if answer["status"] == "feasible_qp":
                assert after <= 1e-6
            result[e] = output
            self.records.append({**request, **answer, "roundtrip_ms": elapsed,
                                 "residual_before": float(before), "float32_residual_after": after})
        return result

    def close(self):
        self.process.stdin.close()
        try:
            code = self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)
            raise RuntimeError("QP worker did not stop after input EOF")
        self.process.stdout.close()
        if code != 0:
            raise RuntimeError(f"QP worker exited with {code}")
