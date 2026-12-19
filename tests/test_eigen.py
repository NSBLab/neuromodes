from pathlib import Path

import h5py
import numpy as np
import pytest
from lapy.shapedna import normalize_ev

from neuromodes.eigen import (
    EigenSolver,
    get_eigengroup_inds,
    is_orthonormal_basis,
)
from neuromodes.io import fetch_example_map, fetch_example_surf, fetch_example_vol
from neuromodes.mesh import normalize_vol
from neuromodes.stats import sigmoid_rescale, zscorew


def test_vol_modes():
    for hemi in ['L', 'R']:
        for structure in ['thalamus', 'hippocampus', 'striatum', 'isocortex']:
            if structure == 'isocortex':
                vol = fetch_example_vol(structure=structure, species='mouse', template='AMBA',
                                        res='200um', hemi=hemi)
            else:
                vol = fetch_example_vol(structure=structure, hemi=hemi)

            # test hetero while we're at it
            hetero = np.abs(np.random.default_rng(0).standard_normal(vol.v.shape[0]))
            solver = EigenSolver(vol)
            solver.hetero = hetero
            solver.solve(10, seed=0)

            # check that evals are in ascending order
            assert np.all(np.diff(solver.evals) > 0), \
                f"Eigenvalues are not sorted in ascending order for {structure} {hemi}."

            # check that modes are mass-orthonormal
            assert is_orthonormal_basis(solver.emodes, mass=solver.mass), \
                f"Eigenmodes are not mass-orthonormal for {structure} {hemi}."

@pytest.fixture(scope="module")
def surf_medmask():
    return fetch_example_surf(res='4k')

@pytest.fixture(scope="module")
def solver(surf_medmask):
    surf, medmask = surf_medmask
    myelinmap = fetch_example_map(data="myelinmap", res="4k")[medmask]
    solver = EigenSolver(surf, mask=medmask)
    solver.hetero = sigmoid_rescale(zscorew(myelinmap, solver.mass), steepness=0.5, upper=2.0)
    return solver

@pytest.fixture(scope="module")
def hetero(solver):
    return solver.hetero

def test_invalid_mask_shape(surf_medmask):
    surf, _ = surf_medmask
    bad_mask = np.ones(10, dtype=bool)
    with pytest.raises(ValueError, match="mask"):
        EigenSolver(surf, mask=bad_mask)

def test_lump_init(surf_medmask):
    surf, medmask = surf_medmask
    solver = EigenSolver(surf, mask=medmask, lump=True)

    assert solver.lump
    assert solver.mass.nnz == solver.n_verts

def test_invalid_lump(surf_medmask):
    surf, medmask = surf_medmask
    with pytest.raises(TypeError, match="lump must be True or False"):
        EigenSolver(surf, mask=medmask, lump='you tell me')

def test_hetero_init(surf_medmask):
    surf, medmask = surf_medmask
    hetero = np.arange(sum(medmask))
    solver = EigenSolver(surf, mask=medmask)
    solver.hetero = hetero
    solver_h = EigenSolver(surf, mask=medmask, hetero=hetero)

    assert np.allclose(solver_h.hetero, hetero)
    assert np.array_equal(solver_h.stiffness.data, solver.stiffness.data), \
        'Stiffness matrices do not match when hetero is set in init vs. after init.'

def test_no_hetero(surf_medmask):
    surf, medmask = surf_medmask
    homo_solver = EigenSolver(surf, mask=medmask)
    homo_solver.solve(10) # hardcoded to 10 to match the saved prior_modes

    # Load homogeneous eigenmodes/eigenvalues for comparison
    test_data = Path(__file__).parent / 'test_data'
    prior_modes = np.load(test_data / 'sp-human_tpl-fsLR_den-4k_hemi-L_midthickness-emodes.npy')
    prior_evals = np.load(test_data / 'sp-human_tpl-fsLR_den-4k_hemi-L_midthickness-evals.npy')

    for i in range(1, homo_solver.n_modes):  # TODO: use allclose(np.abs())
        assert np.abs(np.corrcoef(homo_solver.emodes[:, i], prior_modes[:, i])[0, 1]) > 0.99, \
            f'Eigenmode {i} does not match the previously computed homogeneous result.'
        assert np.allclose(homo_solver.evals[i], prior_evals[i], rtol=0.1), \
            f'Eigenvalue {i} does not match the previously computed homogeneous result.'

def test_invalid_hetero_shape(surf_medmask):
    surf, medmask = surf_medmask
    bad_hetero = np.ones(10)
    with pytest.raises(ValueError, match=r"shape \(n_verts,\) = \(3619,\)"):
        EigenSolver(surf, mask=medmask).hetero = bad_hetero

def test_nan_hetero(surf_medmask):
    surf, medmask = surf_medmask
    bad_hetero = np.ones(medmask.sum())
    bad_hetero[0] = np.nan
    with pytest.raises(ValueError, match="array must not contain infs or NaNs"):
        EigenSolver(surf, mask=medmask).hetero = bad_hetero

    bad_hetero[0] = np.inf
    with pytest.raises(ValueError, match="array must not contain infs or NaNs"):
        EigenSolver(surf, mask=medmask).hetero = bad_hetero

def test_hetero_ones(surf_medmask):
    surf, medmask = surf_medmask
    hetero = np.ones(sum(medmask))

    # If hetero is all ones, this should give the same stiffness matrix
    homo_solver = EigenSolver(surf, mask=medmask).solve(20)
    hetero_solver = EigenSolver(surf, mask=medmask)
    hetero_solver.hetero = hetero
    hetero_solver.solve(20)

    assert np.allclose(hetero_solver.evals, homo_solver.evals), \
        'Eigenvalues with hetero=ones do not match homogeneous eigenvalues.'
    for i in range(homo_solver.n_modes):
        assert np.allclose(hetero_solver.emodes[:, i], homo_solver.emodes[:, i], atol=1e-4), \
            f'Eigenmode {i+1} with hetero=ones does not match its homogeneous equivalent.'

def test_real_heteromaps():
    mesh, medmask = fetch_example_surf() # 32k to match included maps
    solver = EigenSolver(mesh, mask=medmask)

    map_names = ['fcgradient1', 'myelinmap', 'ndi', 'odi', 'thickness']
    heteros = np.stack([fetch_example_map(m)[medmask] for m in map_names], axis=1)
    heteros_z = zscorew(heteros, solver.mass)
    heteros_zsig = sigmoid_rescale(heteros_z, upper=2)

    # just test that LBO can be computed without error
    for i in range(len(map_names)):
        solver.hetero = heteros_zsig[:, i]

def test_symmetric_mass(solver):
    diff = solver.mass - solver.mass.transpose()
    assert abs(diff).max() == 0, 'Mass matrix is not symmetric.'

def test_mass_rowsums(solver):
    mass_rowsums = solver.mass.sum(axis=1).A1
    mass_lumped_solver = EigenSolver(solver.geometry)
    mass_lumped_solver.lump = True
    mass_lumped = mass_lumped_solver.mass.data
    np.testing.assert_allclose(mass_rowsums, mass_lumped,
                                  err_msg='Mass matrix row sums do not match lumped mass diagonal.')

def test_symmetric_stiffness(solver):
    diff = solver.stiffness - solver.stiffness.transpose()
    assert abs(diff).max() == 0, 'Stiffness matrix is not symmetric.'

def test_stiffness_rowsums(solver):
    assert abs(solver.stiffness.sum(axis=1)).max() < 2e-6
        
def test_seeded_modes(solver):
    n_modes = 16
    solver.solve(n_modes, align_emodes=False, set_first_emode=False, seed=36)
    emodes1 = solver.emodes.copy()
    evals1 = solver.evals.copy()

    solver.solve(n_modes, align_emodes=False, set_first_emode=False, seed=36)
    emodes2 = solver.emodes.copy()
    evals2 = solver.evals.copy()

    assert (emodes1 == emodes2).all(), 'Modes from same seed are not identical.'
    assert (evals1 == evals2).all(), 'Eigenvalues from same seed are not identical.'

    solver.solve(n_modes, align_emodes=False, set_first_emode=False, seed=37)
    emodes3 = solver.emodes.copy()
    evals3 = solver.evals.copy()

    assert not (emodes1 == emodes3).all(), 'Modes from different seeds should not be identical.'
    assert not (evals1 == evals3).all(), 'Eigenvalues from different seeds should not be identical.'

def test_generator_seeded_modes(solver):
    n_modes = 16
    rng = np.random.default_rng(0)
    solver.solve(n_modes, align_emodes=False, set_first_emode=False,
                    seed=rng)
    emodes1 = solver.emodes.copy()
    evals1 = solver.evals.copy()

    # Reset the generator to ensure the same sequence of random numbers
    rng = np.random.default_rng(0)
    solver.solve(n_modes, align_emodes=False, set_first_emode=False,
                    seed=rng)
    emodes2 = solver.emodes.copy()
    evals2 = solver.evals.copy()
    assert (emodes1 == emodes2).all(), 'Modes from same seed generator are not identical.'
    assert (evals1 == evals2).all(), 'Eigenvalues from same seed generator are not identical.'

    rng = np.random.default_rng(1)
    solver.solve(n_modes, align_emodes=False, set_first_emode=False,
                    seed=rng)
    emodes3 = solver.emodes.copy()
    evals3 = solver.evals.copy()
    assert not (emodes1 == emodes3).all(), 'Modes from different seed generators are identical.'
    assert not (evals1 == evals3).all(), 'Eigenvalues from different seed generators are identical.'

def test_vector_seeded_modes(solver):
    n_modes = 16
    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(size=solver.n_verts)

    solver.solve(n_modes, align_emodes=False, set_first_emode=False, v0=v0)
    emodes1 = solver.emodes.copy()
    evals1 = solver.evals.copy()

    # Reuse the same seed vector
    solver.solve(n_modes, align_emodes=False, set_first_emode=False, v0=v0)
    emodes2 = solver.emodes.copy()
    evals2 = solver.evals.copy()

    assert (emodes1 == emodes2).all(), 'Modes from same seed vector are not identical.'
    assert (evals1 == evals2).all(), 'Eigenvalues from same seed vector are not identical.'

    v0_diff = rng.standard_normal(size=solver.n_verts)

    solver.solve(n_modes, align_emodes=False, set_first_emode=False,
                    v0=v0_diff)
    emodes3 = solver.emodes.copy()
    evals3 = solver.evals.copy()

    assert not (emodes1 == emodes3).all(), 'Modes from different seed vectors are identical.'
    assert not (evals1 == evals3).all(), 'Eigenvalues from different seed vectors are identical.'

def test_invalid_vector_seed(solver):
    with pytest.raises(ValueError,
                       match=r"v0 must have shape \(n_verts,\) = \(3619,\)."):
        solver.solve(2400, v0=np.ones(10))

def test_reading_writing_h5_all_modes(solver, tmp_path):
    h5_path = tmp_path / "solver.h5"
    solver.write_h5(h5_path)
    solver2 = EigenSolver.read_h5(h5_path)

    for attr in ['lump', 'use_cholmod', 'n_verts', 'n_modes']:
        assert getattr(solver2, attr) == getattr(solver, attr), \
            f"Attribute '{attr}' read from HDF5 does not match."

    for dense in ['hetero', 'mask', 'emodes', 'evals']:
        assert np.allclose(getattr(solver2, dense), getattr(solver, dense)), \
            f"Dataset '{dense}' read from HDF5 does not match."

    for sparse in ['mass', 'stiffness']:
        assert np.allclose(getattr(solver2, sparse).toarray(), getattr(solver, sparse).toarray()), \
            f"Sparse dataset '{sparse}' read from HDF5 does not match."

    # check solver config while we're here
    for key in solver._solve_config:
        if key == "v0":
            np.testing.assert_array_equal(solver2._solve_config[key], solver._solve_config[key])
        else:
            assert solver2._solve_config[key] == solver._solve_config[key], \
                f"Solver config '{key}' read from HDF5 does not match."

def test_reading_writing_h5_zero_modes(solver, tmp_path):
    h5_path = tmp_path / "solver_zero.h5"

    solver.write_h5(h5_path, n_modes=0)

    # No modes should be saved
    with h5py.File(h5_path, 'r') as f:
        assert 'mass' in f, "HDF5 file should contain 'mass' dataset."
        assert 'emodes' not in f, "HDF5 file should not contain 'emodes' dataset when n_modes=0."
        assert 'evals' not in f, "HDF5 file should not contain 'evals' dataset when n_modes=0."
        assert 'n_modes' not in f.attrs, \
            "HDF5 file should not have 'n_modes' attribute when n_modes=0."

    # Reading back should yield a solver with no modes
    solver = EigenSolver.read_h5(h5_path, n_modes=0)
    assert solver._emodes is None, "Expected no modes read from HDF5."
    assert solver._evals is None, "Expected no eigenvalues read from HDF5."
    assert solver._n_modes is None, \
        "Expected n_modes to be None for solver read from HDF5 with n_modes=0."


def test_reading_writing_h5_more_modes(solver, tmp_path):
    h5_path = tmp_path / "solver_more.h5"

    with pytest.raises(ValueError, match=r"in the range \[0, self.n_modes = 16\], or None"):
        solver.write_h5(h5_path, n_modes=solver.n_modes + 1)

@pytest.mark.parametrize("n_modes", [0, 1])
def test_reading_writing_h5_unsolved_modes(surf_medmask, n_modes, tmp_path):
    h5_path = tmp_path / "solver_unsolved.h5"
    s = EigenSolver(*surf_medmask)

    with pytest.raises(ValueError, match="Eigenmodes not found. Please run the solve"):
        s.write_h5(h5_path, n_modes=n_modes)

    s.write_h5(h5_path)

    with pytest.raises(ValueError, match="No modes were saved, but n_modes"):
        EigenSolver.read_h5(h5_path, n_modes=1)

    s2 = EigenSolver.read_h5(h5_path)
    assert s2._emodes is None, "Expected no modes read from HDF5."
    assert s2._evals is None, "Expected no eigenvalues read from HDF5."
    assert s2._n_modes is None, "Expected n_modes to be None for unsolved solver read from HDF5."

def test_reading_writing_h5_some_modes(solver, tmp_path):
    alln = solver.n_modes
    halfn = solver.n_modes // 2
    error_msg = "Unexpected number of modes read from HDF5."

    # write default modes and see how many are read back
    h5_path = tmp_path / "solver_default.h5"
    solver.write_h5(h5_path, n_modes=None)
    
    solver2 = EigenSolver.read_h5(h5_path, n_modes=None)
    np.testing.assert_allclose(solver2.emodes, solver.emodes, err_msg=error_msg)

    solver2 = EigenSolver.read_h5(h5_path, n_modes=halfn)
    np.testing.assert_allclose(solver2.emodes, solver.emodes[:, :halfn], err_msg=error_msg)

    solver2 = EigenSolver.read_h5(h5_path, n_modes=alln)
    np.testing.assert_allclose(solver2.emodes, solver.emodes[:, :alln], err_msg=error_msg)

    # write alln modes and see how many are read back
    h5_path = tmp_path / "solver_all.h5"
    solver.write_h5(h5_path, n_modes=alln)

    solver3 = EigenSolver.read_h5(h5_path, n_modes=None)
    np.testing.assert_allclose(solver3.emodes, solver.emodes, err_msg=error_msg)

    solver3 = EigenSolver.read_h5(h5_path, n_modes=halfn)
    np.testing.assert_allclose(solver3.emodes, solver.emodes[:, :halfn], err_msg=error_msg)

    solver3 = EigenSolver.read_h5(h5_path, n_modes=alln)
    np.testing.assert_allclose(solver3.emodes, solver.emodes[:, :alln], err_msg=error_msg)

    # write halfn modes and see how many are read back
    h5_path = tmp_path / "solver_half.h5"
    solver.write_h5(h5_path, n_modes=halfn)

    solver4 = EigenSolver.read_h5(h5_path, n_modes=None)
    np.testing.assert_allclose(solver4.emodes, solver.emodes[:, :halfn], err_msg=error_msg)

    solver4 = EigenSolver.read_h5(h5_path, n_modes=halfn)
    np.testing.assert_allclose(solver4.emodes, solver.emodes[:, :halfn], err_msg=error_msg)

def test_eigs_alias_cache_setters(solver):
    solver = solver.solve(2)

    original_hetero = solver.hetero.copy()
    hetero = np.ones(solver.n_verts)

    # Changing hetero should clear the cached eigenpairs
    solver.hetero = hetero
    with pytest.raises(ValueError, match="Eigenmodes not found"):
        _ = solver.emodes
    with pytest.raises(ValueError, match="Eigenmodes not found"):
        _ = solver.n_modes
    with pytest.raises(ValueError, match="Eigenvalues not found"):
        _ = solver.evals

    solver.solve(2)

    # Supplying the same hetero should not clear the cached eigenpairs
    solver.hetero = solver.hetero
    assert solver.emodes is not None
    assert solver.n_modes == 2
    assert solver.evals is not None

    # Changing lump should clear the cached eigenpairs
    solver.lump = True
    with pytest.raises(ValueError, match="Eigenmodes not found"):
        _ = solver.emodes
    with pytest.raises(ValueError, match="Eigenmodes not found"):
        _ = solver.n_modes
    with pytest.raises(ValueError, match="Eigenvalues not found"):
        _ = solver.evals
    solver.hetero = original_hetero
    solver.lump = False

    solver.solve(2)

    # Supplying the same lump should not clear the cached eigenpairs
    solver.lump = solver.lump
    assert solver.emodes is not None
    assert solver.n_modes == 2
    assert solver.evals is not None

def test_unsettables(surf_medmask):
    surf, medmask = surf_medmask
    solver = EigenSolver(surf, mask=medmask)

    with pytest.raises(AttributeError, match="mass is read-only"):
        solver.mass = solver.mass
    with pytest.raises(AttributeError, match="stiffness is read-only"):
        solver.stiffness = solver.stiffness
    with pytest.raises(AttributeError):
        solver.geometry = solver.geometry
    with pytest.raises(AttributeError):
        solver.mask = solver.mask
def test_reading_writing_h5_solve_config(solver, tmp_path):
    h5_path = tmp_path / "solver_seed.h5"
    sigma = 1
    seed = 2400
    v0 = np.random.default_rng(seed).standard_normal(size=solver.n_verts)
    set_first_emode = False
    align_emodes = False

    solver.solve(2, sigma=sigma, seed=seed, v0=v0, set_first_emode=set_first_emode, align_emodes=align_emodes)
    solver.write_h5(h5_path)
    solver.solve(16, seed=0)

    solver2 = EigenSolver.read_h5(h5_path)
    assert solver2._solve_config["sigma"] == sigma, \
        "Sigma value read from HDF5 does not match the saved value."
    assert solver2._solve_config["seed"] == seed, \
        "Seed value read from HDF5 does not match the saved value."
    np.testing.assert_allclose(solver2._solve_config["v0"], v0, err_msg="v0 values do not match.")
    assert solver2._solve_config["set_first_emode"] == set_first_emode, \
        "set_first_emode value read from HDF5 does not match the saved value."
    assert solver2._solve_config["align_emodes"] == align_emodes, \
        "align_emodes value read from HDF5 does not match the saved value."

def test_unaligned_modes(solver, surf_medmask):
    seed = 0
    solver.solve(16, align_emodes=True, seed=seed)
    emodes = solver.emodes
    surf, medmask = surf_medmask
    unalign_solver = EigenSolver(surf, mask=medmask)
    unalign_solver.hetero = solver.hetero
    emodes_unalign = unalign_solver.solve(solver.n_modes, align_emodes=False, seed=seed).emodes
    
    assert not np.all(emodes_unalign[0, :] >= 0), \
        'Unaligned first vertex should have both positive and negative values.'
    assert np.all(emodes[0, :] >= 0), 'Aligned first vertex has negative values.'
    assert (abs(emodes) == abs(emodes_unalign)).all(), \
    'Absolute values of unaligned modes do not match those of aligned modes.'

def test_solve_lumped_mass(solver, surf_medmask):
    surf, medmask = surf_medmask
    n_modes = 16
    solver.solve(n_modes)

    # Get modes after solving with lumped mass matrix
    emodes_lump = EigenSolver(surf, mask=medmask, lump=True, hetero=solver.hetero).solve(
        n_modes
        ).emodes

    for i in range(n_modes):
        mse = np.mean((solver.emodes[:, i] - emodes_lump[:, i])**2)
        assert mse < 1e-4, f'Mode {i} has MSE {mse:.2e} between lumped and consistent mass ' \
            'solutions, which is above the threshold of 1e-4.'

def test_solutions(solver):
    emodes = solver.emodes
    evals = solver.evals

    assert emodes.shape == (solver.n_verts,
                           solver.n_modes), (f'Eigenmodes have shape {emodes.shape}, should be '
                                            f'{(solver.n_verts, solver.n_modes)}.')
    assert len(evals) == solver.n_modes, (f'Eigenvalues has length {len(evals)}, should be '
                                         f'{solver.n_modes}.')
    assert np.all(np.diff(evals) > 0), 'Eigenvalues are not sorted in descending order.'

def test_n_modes_consistency(solver, surf_medmask):
    surf, medmask = surf_medmask

    # Solve for more modes and check that the first 16 modes are approximately the same
    # TODO: may as well use 100 modes in the fixture and instead solve for fewer here?
    solver_more_modes = EigenSolver(surf, mask=medmask)
    solver_more_modes.hetero = solver.hetero
    solver_more_modes.solve(100)
    assert np.allclose(solver.emodes, solver_more_modes.emodes[:, :16], atol=1e-4), \
        'Modes differ when solving for different n_modes.'
    
def test_normalized_surf(solver):
    surf = solver.geometry
    solver.solve(16)

    # Use LaPy to normalize evals
    evals_lapy = normalize_ev(surf, solver.evals)

    # Normalize mesh before EigenSolver
    surf_norm = surf.__class__(surf.v, surf.t)  # Avoid in-place modification
    surf_norm.normalize_()
    solver_norm = EigenSolver(surf_norm)
    solver_norm.hetero = solver.hetero
    solver_norm.solve(16)

    # Check that evals match between the two normalization approaches
    assert np.allclose(evals_lapy, solver_norm.evals, atol=1e-20), \
    'Evals from LaPy normalization do not match evals from EigenSolver normalization.'

def test_normalized_vol():
    # Above test but for volumes
    hippo = fetch_example_vol('hippocampus')
    volser = EigenSolver(hippo)
    volser.hetero = np.arange(volser.n_verts) * 2 / volser.n_verts
    volser.solve(16, seed=0)
    evals_lapy = normalize_ev(volser.geometry, volser.evals)
    volser_norm = EigenSolver(normalize_vol(hippo))
    volser_norm.hetero = volser.hetero
    volser_norm.solve(16, seed=0)

    assert np.allclose(evals_lapy, volser_norm.evals, atol=1e-20), \
    'Evals from LaPy normalization do not match evals from EigenSolver normalization.'

def test_constant_mode1(solver, surf_medmask):
    surf, medmask = surf_medmask
    emode1 = solver.emodes[:, 0]
    
    solver_unset = EigenSolver(surf, mask=medmask)
    solver_unset.hetero = solver.hetero
    solver_unset.solve(2, set_first_emode=False)
    emode1_unfixed = solver_unset.emodes[:, 0]
    eval1_unfixed = solver_unset.evals[0]

    assert (emode1 == emode1[0]).all(), 'Fixed first mode is not exactly constant.'
    assert not (emode1_unfixed == emode1_unfixed[0]).all(), \
        'Unfixed first mode is exactly constant.'
    assert np.allclose(emode1_unfixed, emode1[0],
                       atol=1e-4), 'Unfixed first mode is not approximately constant.'
    assert np.isclose(np.mean(emode1_unfixed), emode1[0],
                      atol=1e-6), 'Mean of unfixed first mode is not close to fixed value.'
    assert eval1_unfixed < 1e-6, 'First eigenvalue of unfixed first mode is not close to 0.'

def test_positive_sigma(solver, surf_medmask):
    surf, medmask = surf_medmask
    emodes = solver.emodes
    evals = solver.evals

    solver_pos_sigma = EigenSolver(surf, mask=medmask)
    solver_pos_sigma.hetero = solver.hetero
    with pytest.warns(UserWarning, match=r"emodes\[:, 0\] will not be set"):
        solver_pos_sigma.solve(solver.n_modes, sigma=1e-4)
    emodes_pos_sigma = solver_pos_sigma.emodes
    evals_pos_sigma = solver_pos_sigma.evals

    assert np.allclose(evals, evals_pos_sigma, atol=1e-4), \
        'Eigenvalues differ with positive sigma.'
    assert np.allclose(emodes, emodes_pos_sigma, atol=1e-4), \
        'Eigenmodes differ with positive sigma.'

def test_check_orthonorm(solver):
    emodes = solver.emodes

    # Check that modes are not orthonormal in Euclidean space
    with pytest.warns(UserWarning, match="Mass"):
        assert not is_orthonormal_basis(emodes)

    emodes[:, 0] += 0.1 # Destroy mass-orthonormality by changing first mode's value

    assert not is_orthonormal_basis(emodes, solver.mass)

def test_check_euclidean_orthonorm():
    # Create orthonormal vectors in Euclidean space
    vecs = np.eye(5)[:, [2, 0, 4, 1]]

    with pytest.warns(UserWarning, match="Mass"):
        assert is_orthonormal_basis(vecs)
    assert is_orthonormal_basis(vecs, mass=np.eye(5)) # type: ignore
    assert not is_orthonormal_basis(vecs, mass=np.ones((5, 5))) # type: ignore

def test_get_eigengroup_inds(solver):
    # Test that function returns correct groups for 8 modes
    groups = get_eigengroup_inds(8)
    expected_groups = [np.array([0]), np.array([1, 2, 3]), np.array([4, 5, 6, 7])]
    for g, expected in zip(groups, expected_groups):
        assert np.array_equal(g, expected), f'Expected group {expected}, got {g}.'

    # Check on solver
    groups = get_eigengroup_inds(solver.n_modes)
    last_mode = groups[-1][-1] + 1
    assert solver.emodes[:, :last_mode].shape == solver.emodes.shape, \
        'Last eigengroup indices do not match number of modes.'