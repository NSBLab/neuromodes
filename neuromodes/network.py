"""
Module for generating models of cortical structural connectomes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from warnings import warn

import numpy as np

from neuromodes.stats import _dot_nd, _multiply_nd
from neuromodes.validation import (
    _check_n_modes,
    _check_n_verts,
    _process_mass_matrix,
    _process_mode_ids,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from scipy.sparse import csc_matrix

    from neuromodes.validation import ModeCountInput, ModeIdInput

def compute_gem(
    emodes: NDArray[np.floating],
    evals: NDArray[np.floating],
    r: float = 9.53,
    mass: csc_matrix | None = None,
    mode_counts: ModeCountInput | None = None,
    mode_ids: ModeIdInput | None = None,
    weighted_pinv: bool = True
) -> NDArray[np.floating]:
    """
    Generate a model structural connectome using the Geometric Eigenmode Model [1]_.

    Parameters
    ----------
    emodes : array-like
        The eigenmodes array of shape ``(n_verts, n_modes)``, where ``n_verts`` is the number of
        vertices and ``n_modes`` is the number of eigenmodes.
    evals : array-like
        The eigenvalues array of shape ``(n_modes,)``.
    r : float, optional
        Spatial scale parameter for the Green's function, in millimeters. Default is ``9.53``.
    mass : spmatrix | NDArray[np.floating] | None, optional
        The mass matrix of shape ``(n_verts, n_verts)``. If ``weighted_pinv`` is ``False``, this
        parameter is ignored. If ``None``, the identity matrix is used, corresponding to an
        assumption that the eigenmodes are orthonormal in Euclidean space (equivalent to a uniform
        mesh). Default is ``None``.
    mode_counts : list[int] | int | None, optional
        Number of eigenmodes to use. Default is ``None``. To use the optimal results as derived in 
        [1]_, set ``mode_counts=108``.
    weighted_pinv : bool, optional
        Whether to incorporate mass-weighting when computing the pseudoinverse of eigenmodes (see
        Notes). This accounts for mesh irregularities but differs from the original implementation
        [1]_. Default is ``True``.
    checks : bool, optional
        Whether to validate types and shapes of ``emodes``, ``evals``, and ``mass`` before
        computation. Default is ``True``.

    Returns
    -------
    np.ndarray
        The generated structural connectivity matrix of shape ``(n_verts, n_verts)``.

    Raises
    ------
    ValueError
        If ``r`` is not a positive number.
    ValueError
        If ``k`` is not a positive integer in the range [1, ``n_modes``].

    Notes
    -----
    1. If comparing this model to empirical connectomes, it is recommended to threshold the returned
       matrix to match the density of the empirical data.

    2. Prior work has treated ``r`` and ``k`` as free parameters to fit empirical data [1]_, with the
       default value reflecting an optimal fit to human diffusion MRI data. Consider adjusting these
       parameters, as their optima can vary across analyses (e.g., different surfaces, heterogeneous
       modes, parcellated connectomes, empirical data, fitting metrics, etc.).
    
    3. While the model can be computed using non-cortical modes, users should consider whether this is
       theoretically sensible and physiologically plausible.

    In Euclidean space, the pseudoinverse of a matrix A (with full column rank) is given by A⁺ =
    (AᵀA)⁻¹Aᵀ. For a linear system Ax = b, x = A⁺b minimizes the Euclidean L2 norm of the residuals,
    (b - Ax)ᵀ(b - Ax). However, since this vector is defined on a discrete manifold (e.g., a
    cortical map), the L2 norm becomes the mass-weighted inner product (b - Ax)ᵀM(b - Ax), where M
    is the mass matrix. The pseudoinverse must therefore adjust accordingly to minimize this
    mass-weighted L2 norm. Its formula can be derived from the property of the residuals vector
    being mass-orthogonal to all columns of A:

    AᵀM(b - Ax) = 0
         AᵀMb = AᵀMAx
            x = (AᵀMA)⁻¹AᵀMb
              = A⁺b
           A⁺ = (AᵀMA)⁻¹AᵀM
    
    For an orthonormal basis Ψ (e.g., eigenmodes), this simplifies to Ψ⁺ = ΨᵀM, which is used when
    ``weighted_pinv`` is ``True``.

    References
    ----------
    ..  [1] Normand, F., et al. (2025). Geometric constraints on the architecture of mammalian
        cortical connectomes. BioRxiv. https://doi.org/10.1101/2025.09.17.676944
    """
    # Format / validate arguments
    if r < 0:
        raise ValueError("Parameter r must be a non-negative number.")
    n_verts = _check_n_verts(emodes=emodes, mass=mass)
    n_modes = _check_n_modes(emodes=emodes, evals=evals)
    mode_ids, squeeze_output = _process_mode_ids(mode_counts, mode_ids, n_modes)

    output_dtype = np.result_type(emodes, evals)

    if weighted_pinv: 
        mass = _process_mass_matrix(mass, n_verts, dtype=output_dtype)
    elif mass is not None:
        warn("Mass matrix provided but weighted_pinv is False; mass will be ignored.", UserWarning)

    # Main
    out = np.empty((n_verts, n_verts, len(mode_ids)), dtype=output_dtype)
    filtered_emodes = emodes / (1 + evals * r**2)
    for j, mids in enumerate(mode_ids): 
        if weighted_pinv:
            assert mass is not None # appease pyright
            c = _dot_nd(emodes[:, mids], mass)
        else: 
            c = np.linalg.pinv(emodes[:, mids])

        curr = _multiply_nd(filtered_emodes[:, mids], c)
        np.fill_diagonal(curr, 0)
        curr = np.maximum(curr, 0)
        curr = (curr + curr.T) / 2

        out[:, :, j] = curr / np.max(curr)

    return out.squeeze(axis=-1) if squeeze_output else out
