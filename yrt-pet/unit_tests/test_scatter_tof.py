#!/bin/env python
"""Tests for scripts/scatter/distribute_scatter_tof.py"""

# %% Imports

import os
import sys
import tempfile

import numpy as np
import pytest

fold_py = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(fold_py))
import pyyrtpet as yrt


def _find_scripts_folder():
    """Folder of distribute_scatter_tof.py. The tests may run from the
    source tree or from a copy in the build tree, so look upwards from
    here, and use YRTPET_SCRIPTS_DIR if set."""
    target = os.path.join('scatter', 'distribute_scatter_tof.py')
    candidates = []
    if os.environ.get('YRTPET_SCRIPTS_DIR'):
        candidates.append(os.environ['YRTPET_SCRIPTS_DIR'])
    folder = os.path.abspath(os.path.dirname(__file__))
    while True:
        candidates += [os.path.join(folder, 'scripts'),
                       os.path.join(folder, 'yrt-pet', 'scripts')]
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    for c in candidates:
        if os.path.isfile(os.path.join(c, target)):
            return os.path.join(c, 'scatter')
    raise ImportError('distribute_scatter_tof.py not found, set '
                      'YRTPET_SCRIPTS_DIR to the yrt-pet scripts folder')


sys.path.insert(0, _find_scripts_folder())
import distribute_scatter_tof as dst


# %% Helper functions

N_TOF, N_PLANES, N_ANGLES = 5, 3, 12


def make_scanner():
    scanner = yrt.Scanner(scanner_name='test_scanner', axial_fov=25,
                          crystal_size_z=2.0, crystal_size_trans=2.0,
                          crystal_depth=10.0, scanner_radius=160.8748637480274,
                          dets_per_ring=512, num_rings=8, num_doi=1,
                          max_ring_diff=7, min_ang_diff=1, dets_per_block=32)
    det_coords = yrt.DetRegular(scanner)
    det_coords.generateLUT()
    scanner.setDetectorSetup(det_coords)
    return scanner


def make_geom(scanner, n_tof=N_TOF):
    return dst.ScatterSpaceGeometry.from_scanner(scanner, n_tof, N_PLANES,
                                                 N_ANGLES)


def random_events(scanner, geom, n, rng):
    num_dets = scanner.getNumDets()
    d1 = rng.integers(0, num_dets, n)
    d2 = rng.integers(0, num_dets, n)
    tof = rng.uniform(-0.95, 0.95, n).astype(np.float32) * geom.max_tof_ps
    return d1, d2, tof


# %% Indexing


def test_flat_index_matches_cpp():
    scanner = make_scanner()
    geom = make_geom(scanner)
    det_pos = dst.get_detector_positions(scanner)
    rng = np.random.default_rng(0)
    d1, d2, tof = random_events(scanner, geom, 2000, rng)

    flat, in_range = geom.flat_index(det_pos[d1], det_pos[d2], tof)
    assert np.all(in_range)

    scs = yrt.ScatterSpace(scanner, N_TOF, N_PLANES, N_ANGLES)
    # getFlatIdx uses the strides of the array, which needs to be allocated
    scs.allocate()
    flat_cpp = np.array([
        scs.getFlatIdx(scs.getNearestNeighborIndex(
            scs.histogramBinToScatterSpacePosition(
                yrt.det_pair_tof_t(int(a), int(b), float(t)))))
        for a, b, t in zip(d1, d2, tof)])
    # float32 rounding at bin edges can differ between numpy and C++
    assert np.mean(flat == flat_cpp) > 0.995


def test_negative_tof_swaps_detectors():
    scanner = make_scanner()
    geom = make_geom(scanner)
    det_pos = dst.get_detector_positions(scanner)
    rng = np.random.default_rng(1)
    d1, d2, tof = random_events(scanner, geom, 500, rng)
    flat_a, _ = geom.flat_index(det_pos[d1], det_pos[d2], tof)
    flat_b, _ = geom.flat_index(det_pos[d2], det_pos[d1], -tof)
    np.testing.assert_array_equal(flat_a, flat_b)


def test_tof_beyond_axis_flagged():
    scanner = make_scanner()
    geom = make_geom(scanner)
    det_pos = dst.get_detector_positions(scanner)
    tof = np.array([0.5, -0.5, 1.5, -1.5], dtype=np.float32) * geom.max_tof_ps
    d = np.array([0, 0, 0, 0])
    _, in_range = geom.flat_index(det_pos[d], det_pos[d + 100], tof)
    np.testing.assert_array_equal(in_range, [True, True, False, False])


# %% Plugin options


def test_parse_plugin_options():
    registered = [('FMT_A', 'time_start', 'int'),
                  ('FMT_A', 'time_window', 'float'),
                  ('FMT_A', 'lut_dir', 'string'),
                  ('FMT_B', 'flag_tof', 'bool')]
    out = dst.parse_plugin_options(
        ['time_start=120000', 'time_window=2.2e-9', 'lut_dir=/a/b'],
        registered)
    assert out == {'time_start': 120000, 'time_window': 2.2e-9,
                   'lut_dir': '/a/b', 'flag_tof': None}
    assert isinstance(out['time_start'], int)
    assert dst.parse_plugin_options(['flag_tof=true'],
                                    registered)['flag_tof'] is True
    with pytest.raises(ValueError):
        dst.parse_plugin_options(['not_an_option=1'], registered)


def test_registered_plugin_options_cover_listmode():
    registered = yrt.getPluginOptions()
    assert len(registered) > 0
    assert all(len(r) == 3 for r in registered)


# %% Pooling helpers


def test_rotation_pool_brute_force():
    rng = np.random.default_rng(2)
    x = rng.random((2, N_PLANES, N_ANGLES, N_PLANES, N_ANGLES))
    out = dst.rotation_pool(x)
    for p1 in range(N_PLANES):
        for p2 in range(N_PLANES):
            for a1 in range(N_ANGLES):
                for a2 in range(N_ANGLES):
                    o = (a2 - a1) % N_ANGLES
                    ref = sum(x[:, p1, k, p2, (k + o) % N_ANGLES]
                              for k in range(N_ANGLES))
                    np.testing.assert_allclose(out[:, p1, a1, p2, a2], ref,
                                               rtol=1e-5)


def test_rotation_pool_commutes_with_swap():
    rng = np.random.default_rng(3)
    x = rng.random((2, N_PLANES, N_ANGLES, N_PLANES, N_ANGLES))
    np.testing.assert_allclose(dst.swap_detectors(dst.rotation_pool(x)),
                               dst.rotation_pool(dst.swap_detectors(x)),
                               rtol=1e-5)


def test_randoms_fraction():
    scanner = make_scanner()
    geom = make_geom(scanner)
    # Window covering the whole axis: both orders sum to 2 * axis / window
    w = 4.0 * float(geom.max_tof_ps)
    frac = dst.randoms_fraction_per_tof_bin(geom, w)
    np.testing.assert_allclose(2 * frac.sum(), 0.5)
    # Window inside the axis: all randoms are inside
    w = float(geom.max_tof_ps)
    frac = dst.randoms_fraction_per_tof_bin(geom, w)
    np.testing.assert_allclose(2 * frac.sum(), 1.0)


# %% Profile and scatter


def test_profile_normalized_over_both_orders():
    scanner = make_scanner()
    geom = make_geom(scanner)
    rng = np.random.default_rng(4)
    prompts = rng.poisson(20, geom.shape).astype(np.float32)
    randoms = rng.uniform(0, 10, geom.shape[1:]).astype(np.float32)
    prof, _ = dst.compute_tof_profile(prompts, randoms, geom,
                                      float(geom.max_tof_ps))
    half = prof.sum(axis=0)
    np.testing.assert_allclose(half + dst.swap_detectors(half), 1.0,
                               rtol=1e-5)
    assert np.all(prof >= 0)


def test_known_profile_recovered():
    scanner = make_scanner()
    geom = make_geom(scanner)
    # Signed TOF profile, asymmetric, the same for every LOR
    t = geom.tof_centers_ps
    pos_half = np.exp(-0.5 * ((t - 100.0) / 150.0) ** 2)
    neg_half = np.exp(-0.5 * ((-t - 100.0) / 150.0) ** 2)
    true_prof = np.zeros(geom.shape, dtype=np.float64)
    # Bins with a1 < a2 hold the positive half, their swaps the negative one
    a1 = np.arange(N_ANGLES)[:, None]
    a2 = np.arange(N_ANGLES)[None, :]
    upper = (a1 < a2)[None, None, :, None, :]
    lower = (a1 > a2)[None, None, :, None, :]
    true_prof += np.where(upper, pos_half[:, None, None, None, None], 0)
    true_prof += np.where(lower, neg_half[:, None, None, None, None], 0)
    norm = pos_half.sum() + neg_half.sum()
    true_prof /= norm

    # Flat randoms over the TOF axis, consistent with the given totals
    window = 2.0 * float(geom.max_tof_ps)
    randoms = np.full(geom.shape[1:], 1000.0, dtype=np.float32)
    frac = dst.randoms_fraction_per_tof_bin(geom, window)
    prompts = (1e5 * true_prof +
               randoms[None] * frac[:, None, None, None, None])

    prof, stats = dst.compute_tof_profile(prompts.astype(np.float32),
                                          randoms, geom, window,
                                          smooth_half_width=0, min_counts=0)
    # Bins with a1 == a2 have no counts and are not checked
    sel = np.broadcast_to(upper | lower, geom.shape)
    np.testing.assert_allclose(prof[sel], true_prof[sel], rtol=1e-4,
                               atol=1e-6)


def test_sparse_bins_use_rotation_pool():
    scanner = make_scanner()
    geom = make_geom(scanner)
    prompts = np.zeros(geom.shape, dtype=np.float32)
    prompts[2, 1, 0, 1, 5] = 3.0  # one sparse bin
    prompts[1] = 100.0  # every bin has counts in TOF bin 1
    prof, stats = dst.compute_tof_profile(prompts, None, geom, 1.0,
                                          smooth_half_width=0,
                                          min_counts=1e9)
    assert stats['fraction_fallback'] == 1.0
    # Rotation pooling spreads the sparse bin over all rotations
    assert prof[2, 1, 3, 1, 8] > 0


def test_apply_conserves_scatter():
    scanner = make_scanner()
    geom = make_geom(scanner)
    rng = np.random.default_rng(5)
    prompts = rng.poisson(30, geom.shape).astype(np.float32)
    prof, _ = dst.compute_tof_profile(prompts, None, geom, 1.0)
    s = rng.uniform(0.5, 2.0, geom.shape[1:]).astype(np.float32)
    s = 0.5 * (s + dst.swap_detectors(s))
    s_tof = dst.apply_tof_profile(s, prof, geom)
    half = s_tof.sum(axis=0) * geom.tof_step_mm
    np.testing.assert_allclose(half + dst.swap_detectors(half), s, rtol=1e-4)


# %% End to end


def test_listmode_to_tof_scatter_lookup():
    """List-mode -> TOF profile -> TOF scatter, read back through the C++
    scatter-space lookup at TOF bin centers."""
    scanner = make_scanner()
    geom = make_geom(scanner)
    det_pos = dst.get_detector_positions(scanner)
    rng = np.random.default_rng(6)
    n = 200000
    d1, d2, tof = random_events(scanner, geom, n, rng)

    dtype = np.dtype([('ts', np.uint32), ('d1', np.uint32),
                      ('d2', np.uint32), ('tof', np.float32)])
    lm_np = np.zeros(n, dtype=dtype)
    lm_np['ts'] = np.arange(n)
    lm_np['d1'] = d1
    lm_np['d2'] = d2
    lm_np['tof'] = tof

    with tempfile.TemporaryDirectory() as tmp_dir:
        lm_fname = os.path.join(tmp_dir, 'lm.dat')
        lm_np.tofile(lm_fname)
        lm = yrt.ListModeLUTOwned(scanner, lm_fname, flag_tof=True)

        prompts_tof, hstats = dst.histogram_prompts_tof(
            geom, det_pos, dst.iter_listmode_chunks(lm, chunk_size=50000))
        assert hstats['events'] == n
        assert prompts_tof.sum() == n

        prof, _ = dst.compute_tof_profile(prompts_tof, None, geom, 1.0,
                                          min_counts=0)
        s = np.full(geom.shape[1:], 2.0, dtype=np.float32)
        s_tof = dst.apply_tof_profile(s, prof, geom)

        scs_fname = os.path.join(tmp_dir, 'scatter_tof.scs')
        dst.save_scs(scanner, s_tof, scs_fname)
        np.testing.assert_allclose(dst.load_scs(scanner, scs_fname), s_tof)
        scs = yrt.ScatterSpace(scanner, scs_fname)
        # Both signs of the TOF read the same value
        for k in range(20):
            a, b, t = int(d1[k]), int(d2[k]), float(tof[k])
            val_pos = scs.getProjectionValueFromHistogramBin(
                yrt.det_pair_tof_t(a, b, t))
            val_neg = scs.getProjectionValueFromHistogramBin(
                yrt.det_pair_tof_t(b, a, -t))
            assert val_neg == pytest.approx(val_pos, rel=1e-5, abs=1e-7)

    # With a profile that does not vary in space, the C++ lookup (linear
    # interpolation in all dimensions) returns the stored density at TOF bin
    # centers exactly
    t_prof = np.arange(1, N_TOF + 1, dtype=np.float32)
    prof_const = np.broadcast_to(
        (t_prof / (2 * t_prof.sum()))[:, None, None, None, None],
        geom.shape).astype(np.float32)
    s_tof = dst.apply_tof_profile(s, prof_const, geom)
    with tempfile.TemporaryDirectory() as tmp_dir:
        scs_fname = os.path.join(tmp_dir, 'scatter_tof_const.scs')
        dst.save_scs(scanner, s_tof, scs_fname)
        scs = yrt.ScatterSpace(scanner, scs_fname)
        for k in range(20):
            a, b = int(d1[k]), int(d2[k])
            t_idx = k % N_TOF
            t = float(geom.tof_centers_ps[t_idx])
            expected = 2.0 * prof_const[t_idx, 0, 0, 0, 0] / geom.tof_step_mm
            for histo_bin in (yrt.det_pair_tof_t(a, b, t),
                              yrt.det_pair_tof_t(b, a, -t)):
                val = scs.getProjectionValueFromHistogramBin(histo_bin)
                assert val == pytest.approx(expected, rel=1e-4)
