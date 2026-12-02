import numpy as np
import pytest
from lapy import TriaMesh
from scipy.sparse import coo_array, csgraph

from neuromodes.io import fetch_example_surf, fetch_example_vol
from neuromodes.mesh import mask_mesh
from neuromodes.parcellation import _fill_omitted_vertices, make_parcellation

surfaces = [
    (structure, species, res, hemi)
    for structure, species, res in (
        ("midthickness", "human", "4k"),
        ("midthickness", "human", "32k"),
        ("midthickness", "macaque", "32k"),
        ("midthickness", "marmoset", "32k"),
        ("sphere", "human", "4k"),
    )
    for hemi in ("L",)
]

volumes = [
    (structure, species, template, res, hemi)
    for structure, species, template, res in (
        ("thalamus", "human", "MNI152", "2mm"),
        ("hippocampus", "human", "MNI152", "2mm"),
        ("striatum", "human", "MNI152", "2mm"),
        ("isocortex", "mouse", "AMBA", "200um"),
    )
    for hemi in ("L",)
]

n_parcels = 32
seed = 0

def _assert_valid_parcellation(geometry, parcellation, n_parcels):
    assert parcellation.shape == (len(geometry.v),)
    parcellation_valid = parcellation[parcellation >= 0]

    # Check that all requested labels are present
    assert np.array_equal(np.unique(parcellation_valid), np.arange(n_parcels))

    # Check that each parcel is a single connected component
    adjacency = geometry.adj_sym.tocsr()
    for label in range(n_parcels):
        selected = parcellation == label
        assert csgraph.connected_components(
            adjacency[selected][:, selected], directed=False
        )[0] == 1

def _ari(u, v):
    """Compute the Adjusted Rand Index (ARI) between two 1D label vectors."""
    n = u.shape[0]

    _, u_idx = np.unique(u, return_inverse=True)
    _, v_idx = np.unique(v, return_inverse=True)

    contingency = coo_array(
        (np.ones(n, dtype=np.int64), (u_idx, v_idx)),
        shape=(u_idx.max() + 1, v_idx.max() + 1),
    ).tocsc()

    def _choose2(x):
        return x * (x - 1) // 2

    def _sum_choose2(x): 
        return np.sum(_choose2(x))

    sum_comb_nij = _sum_choose2(contingency.data)
    sum_comb_ai = _sum_choose2(contingency.sum(axis=1))
    sum_comb_bj = _sum_choose2(contingency.sum(axis=0))
    comb_n = _choose2(n)

    expected = (sum_comb_ai * sum_comb_bj) / comb_n
    max_index = 0.5 * (sum_comb_ai + sum_comb_bj)

    if max_index == expected:
        return 1.0

    return (sum_comb_nij - expected) / (max_index - expected)

@pytest.mark.parametrize("structure,species,res,hemi", surfaces)
def test_make_parcellation_surfaces(structure, species, res, hemi):
    surf, medmask = fetch_example_surf(
        structure=structure,
        species=species,
        res=res,
        hemi=hemi
    )
    geometry = mask_mesh(surf, medmask)

    parcellation = make_parcellation(geometry, n_parcels, seed=seed, repair=None)
    _assert_valid_parcellation(geometry, parcellation, n_parcels)

@pytest.mark.parametrize("structure,species,template,res,hemi", volumes)
def test_make_parcellation_volumes(structure, species, template, res, hemi):
    geometry = fetch_example_vol(
        structure=structure,
        species=species,
        template=template,
        res=res,
        hemi=hemi,
    )

    parcellation = make_parcellation(geometry, n_parcels, seed=seed, repair=None)
    _assert_valid_parcellation(geometry, parcellation, n_parcels)

def test_make_parcellation_max_parcels():
    geometry = TriaMesh(
        v=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        t=np.array([[0, 1, 2]]),
    )
    with pytest.warns(UserWarning, match=r"count \(3\) due to scale of mesh. Requests beyond 2"):
        parcellations = make_parcellation(geometry, [2,3], seed=seed, repair=None)

    # 2 parcels should work fine, but 3 should be entirely omitted
    _assert_valid_parcellation(geometry, parcellations[:, 0], 2)
    assert np.all(parcellations[:, 1] == -1)

def test_make_parcellation_n_parcels_overload():
    geometry = TriaMesh(
        v=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        t=np.array([[0, 1, 2]]),
    )
    with pytest.raises(ValueError, match=r"in the range \[1, n_verts = 3\]"):
        make_parcellation(geometry, 4)

def test_make_parcellation_n_parcels_decimal():
    geometry = TriaMesh(
        v=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        t=np.array([[0, 1, 2]]),
    )
    with pytest.raises(TypeError, match=r"n_parcels must be an integer or a sequence of integers"):
        make_parcellation(geometry, 2.400)

def test_make_parcellation_one_parcel():
    geometry, _ = fetch_example_surf(res="4k")
    parcellation = make_parcellation(geometry, 1, seed=seed, repair=None)
    assert np.array_equal(parcellation, np.zeros(len(geometry.v), dtype=int))

@pytest.mark.parametrize("n_parcels", [[1], [2], [1, 1], [2, 2], [2, 1, 2], [1, 2, 3], [1, 1, 2, 2]])
def test_make_parcellation_list_requests(n_parcels):
    geometry, _ = fetch_example_surf(res="4k")
    parcellation = make_parcellation(geometry, n_parcels, seed=seed, repair=None)
    assert parcellation.shape == (len(geometry.v), len(n_parcels))
    for i in range(len(n_parcels)):
        pi = parcellation[:, i]
        _assert_valid_parcellation(geometry, pi, n_parcels[i])
        for j in range(i):
            pj = parcellation[:, j]
            assert np.array_equal(pi, pj) == (n_parcels[i] == n_parcels[j])

def test_make_parcellation_regression():
    # TODO: the file here was generated by running make_parcellation()--in future we can grab a
    # pangcellation from Pri to test against James' original implementation
    geometry, _ = fetch_example_surf(res="32k")
    parcellation = make_parcellation(geometry, 300, seed=seed, repair=None)

    parcellation_prior = np.load("tests/test_data/fslr32k_l_midthickness_parcellation_300.npy")
    assert _ari(parcellation, parcellation_prior) == 1.0

@pytest.mark.parametrize("repair", [None, "nearest"])
def test_make_parcellation_seed(repair): 
    surf, medmask = fetch_example_surf(res="4k")
    geometry = mask_mesh(surf, medmask)
    p1 = make_parcellation(geometry, n_parcels, seed=0, repair=repair)
    p2 = make_parcellation(geometry, n_parcels, seed=0, repair=repair)
    p3 = make_parcellation(geometry, n_parcels, seed=1, repair=repair)

    np.testing.assert_array_equal(p1, p2)
    assert not np.array_equal(p1, p3)
    assert _ari(p1, p3) == 1.0

    # setting the seed as an object to be reused should result in different parcellations 
    # as the seed is updated after each call
    rng = np.random.default_rng(0)
    p4 = make_parcellation(geometry, n_parcels, seed=rng, repair=repair)
    p5 = make_parcellation(geometry, n_parcels, seed=rng, repair=repair)
    assert not np.array_equal(p4, p5)
    assert _ari(p4, p5) == 1.0

@pytest.mark.parametrize("repair", [None, "nearest"])
def test_make_parcellation_hierarchy(repair):
    surf, medmask = fetch_example_surf(res="4k")
    geometry = mask_mesh(surf, medmask)

    n_parcels = [2, 4, 8]
    parcellations = make_parcellation(geometry, n_parcels, seed=seed, repair=repair)
    def _ds(parc, n): # downsample
        return (parc - 1) // n + 1
    assert _ari(parcellations[:, 0], _ds(parcellations[:, 1], 2)) == 1.0
    assert _ari(parcellations[:, 1], _ds(parcellations[:, 2], 2)) == 1.0
    assert _ari(parcellations[:, 0], _ds(parcellations[:, 2], 4)) == 1.0

    # Check that all boundaries of parc2 are in parc4/parc8, and all of parc4 are in parc8
    # parc2_boundaries = _boundary_edges(geometry, parcellations[:, 0])
    # parc4_boundaries = _boundary_edges(geometry, parcellations[:, 1])
    # parc8_boundaries = _boundary_edges(geometry, parcellations[:, 2])

    # parc4_valid = parcellations[:, 1] != -1
    # parc8_valid = parcellations[:, 2] != -1
    
    # assert {edge for edge in parc2_boundaries if parc4_valid[list(edge)].all()} <= parc4_boundaries
    # assert {edge for edge in parc4_boundaries if parc8_valid[list(edge)].all()} <= parc8_boundaries

def test_make_parcellation_repair():
    surf, medmask = fetch_example_surf(res="4k")
    geometry = mask_mesh(surf, medmask)
    parcellation = make_parcellation(geometry, n_parcels, repair=None)
    parcellation_repaired = make_parcellation(geometry, n_parcels, repair="nearest")

    # Check that only -1 vertices were changed
    unassigned = parcellation == -1
    assert not np.any(parcellation_repaired == -1)
    assert _ari(parcellation[~unassigned], parcellation_repaired[~unassigned]) == 1.0

def test_fill_omitted_vertices():
    geometry = TriaMesh(
        v=np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [-3, 0, 0], [0, -4, 0]]),
        t=np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]),
    )

    parcellations = np.array([[-1, -1], [1, -1], [0, 1], [0, 0], [0, 0]])
    repaired = _fill_omitted_vertices(geometry, parcellations)

    assert repaired[0, 0] == 1 # vertex 0's closest label is vertex 1
    assert repaired[0, 1] == 1 # vertex 0's closest label is vertex 2
    assert repaired[1, 1] == 1 # vertex 1's closest label is vertex 2

def test_fill_omitted_vertices_dist_tie():
    geometry = TriaMesh(
        v=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        t=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3]]), 
    )

    parcellations = np.array([[-1], [1], [1], [0]])
    repaired = _fill_omitted_vertices(geometry, parcellations)

    # vertex 0 is equidistant from vertices 1-3, so assign most common label
    assert repaired[0, 0] == 1

def test_fill_omitted_vertices_dist_freq_tie():
    geometry = TriaMesh(
        v=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]]),
        t=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [0, 3, 4]]), 
    )

    parcellations = np.array([[-1], [1], [1], [0], [0]])
    repaired = _fill_omitted_vertices(geometry, parcellations)

    # vertex 0 is equidistant from vertices 1-4, and each label occurs twice, so assign lowest label
    assert repaired[0, 0] == 0

def test_fill_omitted_vertices_no_labelled_neighbours():
    geometry = TriaMesh(
        v=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]]),
        t=np.array([[0, 1, 2], [0, 2, 3]]), 
    )

    parcellations = np.array([[-1], [-1], [-1], [0]])
    with pytest.raises(
        RuntimeError,
        match="cannot repair an unresolved vertex with no labelled neighbour"
        ):
        _fill_omitted_vertices(geometry, parcellations)

def test_fill_omitted_vertices_no_omissions():
    geometry = TriaMesh(
        v=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        t=np.array([[0, 1, 2]]),
    )

    parcellations = np.array([[0], [1], [1]])
    repaired = _fill_omitted_vertices(geometry, parcellations)
    assert np.array_equal(repaired, parcellations)

def test_make_parcellation_repair_invalid():
    surf, _ = fetch_example_surf(res="4k")
    with pytest.raises(
        TypeError,
        match="repair must be None or 'nearest', got 'puzzle-pipes.com'"
        ):
        make_parcellation(surf, 2, repair="puzzle-pipes.com")
