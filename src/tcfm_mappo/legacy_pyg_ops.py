"""Compatibility operators needed by legacy PyG TorchScript exports."""

from __future__ import annotations

from typing import Optional

import torch


_LIBRARIES: list[torch.library.Library] = []
_REGISTERED = False


def _ptr2ind(ptr: torch.Tensor, output_size: int) -> torch.Tensor:
    counts = ptr[1:] - ptr[:-1]
    rows = torch.arange(counts.numel(), device=ptr.device, dtype=ptr.dtype)
    result = torch.repeat_interleave(rows, counts)
    return result[:output_size]


def _ind2ptr(ind: torch.Tensor, size: int) -> torch.Tensor:
    counts = torch.bincount(ind, minlength=size)
    return torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def _radius(
    x: torch.Tensor,
    y: torch.Tensor,
    ptr_x: Optional[torch.Tensor],
    ptr_y: Optional[torch.Tensor],
    radius: float,
    max_num_neighbors: int,
    num_workers: int,
) -> torch.Tensor:
    del num_workers
    if ptr_x is None:
        ptr_x = torch.tensor([0, x.shape[0]], device=x.device, dtype=torch.long)
    if ptr_y is None:
        ptr_y = torch.tensor([0, y.shape[0]], device=y.device, dtype=torch.long)
    if ptr_x.numel() != ptr_y.numel():
        raise ValueError("x and y must contain the same number of batches")

    query_indices: list[torch.Tensor] = []
    source_indices: list[torch.Tensor] = []
    for batch_index in range(ptr_x.numel() - 1):
        x_start, x_end = int(ptr_x[batch_index]), int(ptr_x[batch_index + 1])
        y_start, y_end = int(ptr_y[batch_index]), int(ptr_y[batch_index + 1])
        distances = torch.cdist(y[y_start:y_end], x[x_start:x_end])
        for local_y in range(y_end - y_start):
            neighbors = torch.nonzero(
                distances[local_y] <= radius, as_tuple=False
            ).flatten()[:max_num_neighbors]
            query_indices.append(
                torch.full_like(neighbors, local_y + y_start, dtype=torch.long)
            )
            source_indices.append(neighbors.to(torch.long) + x_start)

    if not query_indices:
        return torch.empty((2, 0), device=x.device, dtype=torch.long)
    return torch.stack(
        (torch.cat(query_indices), torch.cat(source_indices)), dim=0
    )


def _unsupported(*args):
    del args
    raise RuntimeError("This legacy PyG operator is not used by the passage model")


def register_legacy_pyg_ops() -> None:
    """Register schemas required to load the authors' 2022 TorchScript model."""
    global _REGISTERED
    if _REGISTERED:
        return

    sparse = torch.library.Library("torch_sparse", "FRAGMENT")
    sparse.define("ptr2ind(Tensor ptr, int output_size) -> Tensor")
    sparse.define("ind2ptr(Tensor ind, int size) -> Tensor")
    sparse.impl("ptr2ind", _ptr2ind, "CompositeExplicitAutograd")
    sparse.impl("ind2ptr", _ind2ptr, "CompositeExplicitAutograd")

    cluster = torch.library.Library("torch_cluster", "FRAGMENT")
    cluster.define(
        "radius(Tensor x, Tensor y, Tensor? ptr_x, Tensor? ptr_y, float r, "
        "int max_num_neighbors, int num_workers) -> Tensor"
    )
    cluster.impl("radius", _radius, "CompositeExplicitAutograd")

    scatter = torch.library.Library("torch_scatter", "FRAGMENT")
    scatter.define("gather_csr(Tensor src, Tensor indptr, Tensor? out) -> Tensor")
    scatter.define("segment_sum_csr(Tensor src, Tensor indptr, Tensor? out) -> Tensor")
    scatter.define("segment_mean_csr(Tensor src, Tensor indptr, Tensor? out) -> Tensor")
    scatter.define(
        "segment_min_csr(Tensor src, Tensor indptr, Tensor? out) -> (Tensor, Tensor)"
    )
    scatter.define(
        "segment_max_csr(Tensor src, Tensor indptr, Tensor? out) -> (Tensor, Tensor)"
    )
    scatter.define(
        "scatter_mul(Tensor src, Tensor index, int dim, Tensor? out, "
        "int? dim_size) -> Tensor"
    )
    scatter.define(
        "scatter_min(Tensor src, Tensor index, int dim, Tensor? out, "
        "int? dim_size) -> (Tensor, Tensor)"
    )
    scatter.define(
        "scatter_max(Tensor src, Tensor index, int dim, Tensor? out, "
        "int? dim_size) -> (Tensor, Tensor)"
    )
    for name in (
        "gather_csr",
        "segment_sum_csr",
        "segment_mean_csr",
        "segment_min_csr",
        "segment_max_csr",
        "scatter_mul",
        "scatter_min",
        "scatter_max",
    ):
        scatter.impl(name, _unsupported, "CompositeExplicitAutograd")

    _LIBRARIES.extend((sparse, cluster, scatter))
    _REGISTERED = True

