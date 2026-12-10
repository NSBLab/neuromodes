"""Functions for generating hierarchical parcellations of a surface or volume mesh."""

from __future__ import annotations

from collections.abc import Sequence
from heapq import heappop, heappush
from itertools import count
from typing import TYPE_CHECKING, Literal
from warnings import warn

import numpy as np
from lapy import Solver, TetMesh, TriaMesh

from neuromodes.mesh import EmptyMaskError, check_surf, check_vol, mask_mesh
from neuromodes.validation import _is_integer, _is_integer_sequence

if TYPE_CHECKING:
    from numpy.random import Generator
    from numpy.typing import NDArray

def make_parcellation(
    geometry: TriaMesh | TetMesh,
    n_parcels: int | Sequence[int],
    repair: Literal["nearest"] | None = "nearest",
    lump: bool = False,
    check_geometry: bool = True,
    # TODO: consider adding repair="remesh", if it's meaningfully different and not too slow
    # e.g., when an unreferenced vertex appears, add supporting vertices to the mesh where the
    # emode2 sign (determined by interpolation) is the same and resulting cell quality is acceptable
    seed: int | Generator | None = None
    # TODO: add equal_areas=False for MGH method
    # TODO: add use_cholmod=False iff faster
) -> NDArray[np.integer]:
    """
    Generate a parcellation for a surface or volume mesh using the hierarchical algorithm from Pang
    et al. (2025) [1]_, where the mesh is iteratively split using the sign of the second (first
    non-constant) Laplace-Beltrami eigenmode.

    Parameters
    ----------
    geometry : lapy.TriaMesh or lapy.TetMesh
        Surface or volume mesh containing ``n_verts`` vertices. Must be manifold with one connected
        component.
    n_parcels : int or sequence of int
        Number(s) of parcels requested.
    repair : 'nearest' or None, optional
        Method for assigning vertices omitted from complete induced cells. ``'nearest'`` assigns to
        the nearest labelled adjacent vertex (with ties broken by the most common label, then by the
        lowest label).
    lump : bool
        Whether to use the lumped mass matrix in the eigenvalue problem.
    check_geometry : bool
        Whether to check that the input mesh ``geometry`` is manifold with one connected component
        and no unreferenced vertices.
    seed : int or None, optional
        Random seed for reproducibility.

    Returns
    -------
    numpy.ndarray
        The parcellation array of shape ``(n_verts,)`` if ``n_parcels`` is an integer, or
        ``(n_verts, n_requests)`` if ``n_parcels`` is a sequence of integers.

    Raises
    ------
    TypeError
        If ``geometry`` is not an instance of either ``lapy.TriaMesh`` or ``lapy.TetMesh``.
    TypeError
        If ``repair`` is not ``None`` or ``'nearest'``.
    TypeError
        If ``n_parcels`` is not an integer or a sequence of integers.
    ValueError
        If (any value in) ``n_parcels`` is not in the range ``[1, n_verts]``.

    References
    ----------
    ..  [1] Pang, J.C., et al. (2025). Geometric influences on the regional organization of the
        mammalian brain. bioRxiv. https://doi.org/10.1101/2025.01.30.635820
    """
    # Format / validate inputs
    if not isinstance(geometry, (TriaMesh, TetMesh)):
        raise TypeError(f"geometry must be a TriaMesh or TetMesh, got {type(geometry)}")
    if check_geometry:
        if isinstance(geometry, TetMesh):
            check_vol(geometry)
        else:
            check_surf(geometry)
    
    n_verts = geometry.v.shape[0]

    if repair not in (None, "nearest"):
        raise TypeError(f"repair must be None or 'nearest', got '{repair}'")

    if (scalar_request := _is_integer(n_parcels)): 
        n_parcels = [n_parcels]
    elif not _is_integer_sequence(n_parcels):
        raise TypeError("n_parcels must be an integer or a sequence of integers")
    if any(val < 1 or val > n_verts for val in n_parcels):
        raise ValueError(f"n_parcels must be in the range [1, n_verts = {n_verts}]")
    n_parcels_set = np.unique(n_parcels)

    # Handle trivial case of one parcel only
    if np.array_equal(n_parcels_set, 1):
        return np.zeros((n_verts,) if scalar_request else (n_verts, len(n_parcels)), dtype=int)

    parcellations_set = np.full((n_verts, len(n_parcels_set)), -1, dtype=int)

    # Handle trivial case of one parcel amongst other requests
    if n_parcels_set[0] == 1:
        parcellations_set[:, 0] = 0

    # Initialise the heap with the first split
    evals, emodes = Solver(geometry, lump=lump).eigs(2, rng=seed)
    counter = count() # Tiebreaker for equal evals
    iteration = 0
    parcel_masks = [np.ones(n_verts, dtype=bool)]
    heap = [(iteration, evals[1], next(counter), emodes[:, 1] >= 0, parcel_masks[0])]

    for parcel_count in range(2, n_parcels_set[-1] + 1):
        # Split the parcel in two and collect resulting child masks
        # TODO: consider a multiple connected components approach for potential speedup
        parent_mask, child_masks = _split_parcel(geometry, lump, heap, counter, seed)

        if child_masks is None and len(parcel_masks) < n_parcels_set[-1]:
            warn(f"Failed to reach highest requested parcel count ({n_parcels_set[-1]}) due to "
                 f"scale of mesh. Requests beyond {len(parcel_masks)} parcels will be set to -1.")
            break

        # Insert new parcel masks while preserving hierarchical order
        # i.e., parcel n splits into parcels n and n+1, so original n+k becomes n+k+1 for k >= 1
        parent_idx = next(
            i
            for i, mask in enumerate(parcel_masks)
            if mask is parent_mask
            )
        parcel_masks[parent_idx:parent_idx + 1] = child_masks

        if parcel_count in n_parcels_set:
            # Use the current masks to create the parcellation
            col = (n_parcels_set == parcel_count).nonzero()[0][0]
            for j, parcel_mask in enumerate(parcel_masks):
                parcellations_set[parcel_mask, col] = j

    if repair == "nearest":
        # relabel -1s
        parcellations_set = _fill_omitted_vertices(geometry, parcellations_set)

    # assemble parcellations in order requested
    parcellations = parcellations_set[:, np.searchsorted(n_parcels_set, n_parcels)]
    return parcellations[:, 0] if scalar_request else parcellations

def _split_parcel(
    geometry: TriaMesh | TetMesh,
    lump: bool,
    heap: list,
    counter: count,
    seed: int | Generator | None,
) -> tuple[NDArray[np.bool_] | None, list[NDArray[np.bool_]] | None]:
    """
    Split a parcel using its second Laplace-Beltrami eigenmode and push the resulting child parcels
    onto the heap. If a child parcel does not contain any cells (triangles for ``TriaMesh`` or
    tetrahedra for ``TetMesh``), its second eigenpair cannot be computed and so it is not split
    further (leaf node in the hierarchy). Return ``None`` if the next parcel is a leaf node.

    Parameters
    ----------
    geometry : lapy.TriaMesh or lapy.TetMesh
        Surface or volume mesh containing ``n_verts`` vertices. Must be manifold with one connected
        component.
    lump : bool
        Whether to use the lumped mass matrix in the eigenvalue problem.
    heap: list
        List of tuples (iteration, eigenvalue, tiebreaker, eigenmode_sign, mask) representing the
        current state of the hierarchy. Leaf nodes have no eigenmode and an infinite eigenvalue.
    counter: count
        A counter to break ties in the heap (degenerate eigenvalues).
    seed: int | Generator | None
        Random seed for reproducibility.

    Returns
    -------
    tuple
        The parent mask (or ``None`` if the heap is empty) and its child masks (or ``None`` if the
        parent is a leaf node).
    """
    if not heap:
        return None, None

    # Get parcel with lowest iteration (for ties use lowest eigenvalue, then arbitrary counter)
    iteration, _, _, emode2_ispos, parent_mask = heappop(heap)
    if emode2_ispos is None:
        return parent_mask, None

    # Create child masks from emode2 sign
    child_masks = [np.zeros_like(parent_mask), np.zeros_like(parent_mask)]
    for i, child_mask in enumerate(child_masks):
        child_mask[parent_mask] = emode2_ispos if i == 0 else ~emode2_ispos

        try:
            submesh, mapping = mask_mesh(geometry, child_mask, return_mapping=True)
        except EmptyMaskError:
            # Parcel has no cells, so it cannot be split further
            heappush(heap, (iteration + 1, np.inf, next(counter), None, child_mask))
            continue

        # Compute the second eigenpair of child parcel and push with updated mask onto heap
        evals, emodes = Solver(submesh, lump=lump).eigs(2, rng=seed)
        child_mask[:] = False
        child_mask[mapping] = True
        heappush(heap, (iteration + 1, evals[1], next(counter), emodes[:, 1] >= 0, child_mask))

    return parent_mask, child_masks

def _fill_omitted_vertices(
    geometry: TriaMesh | TetMesh,
    parcellations_set: NDArray[np.integer],
) -> NDArray[np.integer]:
    """
    Relabel parcellations' omitted vertices (denoted by -1) using the most frequent label among
    the nearest non-omitted neighbours. Ties in label frequency are resolved by choosing the
    lowest label.

    Parameters
    ----------
    geometry : lapy.TriaMesh or lapy.TetMesh
        Surface or volume mesh containing ``n_verts`` vertices. Must be manifold with one connected
        component.
    parcellations_set : NDArray[np.integer]
        Array of parcellations of shape ``(n_verts, n_requests)``, where omitted vertices are
        denoted by -1. 

    Returns
    -------
    NDArray[np.integer]
        Array of parcellations of shape ``(n_verts, n_requests)``, with omitted vertices relabelled.

    Raises
    ------
    RuntimeError
        If a vertex cannot be repaired because it has no labelled neighbours.
    """
    verts_omitted = (parcellations_set == -1).nonzero()

    if not verts_omitted[0].size:
        # No omissions, no repair
        return parcellations_set
    
    verts_omitted_union = np.unique(verts_omitted[0])
    neighbours_max = {}
    neighbour_distances_max = {}
    for vertex in verts_omitted_union:
        # Get distances to all neighbours
        neighbours = geometry.adj_sym[:, vertex].indices
        distances = np.linalg.norm(geometry.v[neighbours] - geometry.v[vertex], axis=1)

        # Cache sorted distances and neighbour indices
        order = np.argsort(distances, kind="stable")
        neighbours_max[vertex] = neighbours[order]
        neighbour_distances_max[vertex] = distances[order]

    for i in range(parcellations_set.shape[1]):
        # Copy parcellation to avoid in-place mods, which can propagate labels beyond neighbours
        parcellation_og = parcellations_set[:, i].copy()

        # Only vertices labelled before repair can be used as neighbours.
        for vertex in verts_omitted[0][verts_omitted[1] == i]:
            # Get indices of non-omitted adjacent vertices
            neighbours = neighbours_max[vertex]
            # +1 includes label 0 and excludes omitted (-1)
            candidates = (parcellation_og[neighbours] + 1).nonzero()[0]

            if len(candidates) == 0:
                # TODO: consider if this can happen and if we should expand search to 2 steps
                raise RuntimeError("cannot repair an unresolved vertex with no labelled neighbour")

            distances = neighbour_distances_max[vertex][candidates]
            nearest_indices = neighbours[candidates[distances == np.min(distances)]]

            if len(nearest_indices) == 1:
                # Only one nearest neighbour, so use its label
                parcellations_set[vertex, i] = parcellation_og[nearest_indices[0]]
            else:
                # Break distance ties by label frequency, then by the lowest label
                labels, label_counts = np.unique(
                    parcellation_og[nearest_indices],
                    return_counts=True,
                )
                parcellations_set[vertex, i] = labels[label_counts == np.max(label_counts)].min()

    return parcellations_set