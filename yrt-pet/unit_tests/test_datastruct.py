#!/bin/env python
"""Integration tests for YRT-PET"""

# %% Imports

import os
import sys
import json
import tempfile

import numpy as np
import scipy.interpolate as spint

fold_py = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(fold_py))
import pyyrtpet as yrt


# %% Helper functions

def make_scanner():
    # Create scanner
    scanner = yrt.Scanner(scanner_name='test_scanner', axial_fov=25,
                          crystal_size_z=2.0, crystal_size_trans=2.0,
                          crystal_depth=10.0, scanner_radius=160.8748637480274,
                          dets_per_ring=512, num_rings=8, num_doi=1,
                          max_ring_diff=7, min_ang_diff=1, dets_per_block=32)
    det_coords = yrt.DetRegular(scanner)
    det_coords.generateLUT()
    scanner.setDetectorSetup(det_coords)
    return scanner


# %% List-mode


def test_list_mode():
    scanner = make_scanner()
    ts = np.arange(10)
    d1 = np.random.randint(0, 100, ts.size)
    d2 = np.random.randint(0, 100, ts.size)
    tof = np.random.randn(ts.size)
    data = {'ts': ts, 'd1': d1, 'd2': d2, 'tof': tof}
    for flag_tof in [False, True]:
        dtype_list = [('ts', np.uint32), ('d1', np.uint32), ('d2', np.uint32)]
        if flag_tof:
            dtype_list.append(('tof', np.float32))
        dtype = np.dtype(dtype_list)
        lm_np = np.zeros(ts.size, dtype=dtype)
        for dt in dtype_list:
            lm_np[dt[0]] = np.require(data[dt[0]], dtype=dt[1],
                                      requirements=['C_CONTIGUOUS'])
        with tempfile.TemporaryDirectory() as tmp_dir:
            lm_fname = os.path.join(tmp_dir, 'lm.dat')
            lm_np.tofile(lm_fname)
            lm_yrt = yrt.ListModeLUTOwned(scanner, lm_fname, flag_tof=flag_tof)
            lm_ts = lm_yrt.getTimestampArray()
            lm_d1 = lm_yrt.getDetector1Array()
            lm_d2 = lm_yrt.getDetector2Array()
            if flag_tof:
                lm_tof = lm_yrt.getTOFArray()
                np.testing.assert_allclose(tof, lm_tof)
            else:
                np.testing.assert_raises(RuntimeError, lm_yrt.getTOFArray)
            np.testing.assert_allclose(ts, lm_ts)
            np.testing.assert_allclose(d1, lm_d1)
            np.testing.assert_allclose(d2, lm_d2)


# %% Image transformation


def test_image_transform():
    min_val, max_val = 1, 10

    def rescale(sample): return (max_val - min_val) * sample + min_val

    # Simple translation
    x = rescale(np.random.random([12, 13, 14])).astype(np.float32)
    img_params = yrt.ImageParams(14, 13, 12, 28.0, 26.0, 24.0, 1, 2, 3)
    img = yrt.ImageAlias(img_params)
    img.bind(x)
    v_rot = yrt.Vector3D(0.0, 0.0, 0.0)
    v_tr = yrt.Vector3D(2.0, 0.0, 0.0)
    img_t = img.transformImage(v_rot, v_tr)
    x_t = np.array(img_t, copy=False).squeeze()
    np.testing.assert_allclose(x[..., :-1], x_t[..., 1:], rtol=9e-6)
    # Simple rotation
    x = rescale(np.random.random([14, 12, 12])).astype(np.float32)
    img_params = yrt.ImageParams(12, 12, 14, 26.0, 26.0, 28.0)
    img = yrt.ImageAlias(img_params)
    img.bind(x)
    v_rot = yrt.Vector3D(0.0, 0.0, np.pi / 2)
    v_tr = yrt.Vector3D(0.0, 0.0, 0.0)
    img_t = img.transformImage(v_rot, v_tr)
    x_t = np.array(img_t, copy=False).squeeze()
    np.testing.assert_allclose(np.moveaxis(x, 1, 2)[..., ::-1], x_t, rtol=9e-5)

    # Resampling
    x = rescale(np.random.random([12, 13, 14])).astype(np.float32)
    img_params = yrt.ImageParams(14, 13, 12, 28.0, 26.0, 24.0, 1, 2, 3)
    img = yrt.ImageAlias(img_params)
    img.bind(x)
    nx = img_params.nx
    ny = img_params.ny
    nz = img_params.nz
    vx = img_params.vx
    vy = img_params.vy
    vz = img_params.vz
    off_x = img_params.off_x
    off_y = img_params.off_y
    off_z = img_params.off_z
    # Target image
    nx_out = img_params.nx + np.random.randint(-2, 3)
    ny_out = img_params.ny + np.random.randint(-2, 3)
    nz_out = img_params.nz + np.random.randint(-2, 3)
    vx_out = np.maximum(0.1, img_params.vx + np.random.randn())
    vy_out = np.maximum(0.1, img_params.vy + np.random.randn())
    vz_out = np.maximum(0.1, img_params.vz + np.random.randn())
    off_x_out = img_params.off_x + np.random.randn()
    off_y_out = img_params.off_y + np.random.randn()
    off_z_out = img_params.off_z + np.random.randn()
    img_params_out = yrt.ImageParams(
        nx_out, ny_out, nz_out,
        nx_out * vx_out, ny_out * vy_out, nz_out * vz_out,
        off_x_out, off_y_out, off_z_out)
    img_ref = yrt.ImageOwned(img_params_out)
    img_ref.allocate()
    # Reference
    grid_out_i = np.vstack([
        np.reshape(np.meshgrid(*[np.arange(s)
                                 for s in [nz_out, ny_out, nx_out]],
                               indexing='ij'), [3, -1]),
        np.ones([1, nz_out * ny_out * nx_out])])
    xform_out = np.array(
        [[vz_out, 0, 0, -(nz_out - 1) / 2 * vz_out + off_z_out],
         [0, vy_out, 0, -(ny_out - 1) / 2 * vy_out + off_y_out],
         [0, 0, vx_out, -(nx_out - 1) / 2 * vx_out + off_x_out],
         [0, 0, 0, 1]])
    xform_in = np.array(
        [[vz, 0, 0, -(nz - 1) / 2 * vz + off_z],
         [0, vy, 0, -(ny - 1) / 2 * vy + off_y],
         [0, 0, vx, -(nx - 1) / 2 * vx + off_x],
         [0, 0, 0, 1]])
    grid_in_i = np.linalg.inv(xform_in) @ xform_out @ grid_out_i
    # Reference interpolator (zero-padded to match yrt edge behavior)
    x_p = np.pad(x, [(1, 1), ] * 3)
    img_int = spint.RegularGridInterpolator(
        [np.arange(s) - 1 for s in x_p.shape], x_p,
        bounds_error=False, fill_value=0, method='linear')
    x_r_sp = np.reshape(img_int(grid_in_i[:3].T), [nz_out, ny_out, nx_out])
    img_r = img.resampleImage(img_ref)
    x_r = np.squeeze(np.array(img_r, copy=False))
    np.testing.assert_allclose(x_r_sp, x_r, rtol=1e-3)


# %% Rebinning


def test_rebinning():
    scanner = yrt.Scanner(scanner_name='test_scanner', axial_fov=48,
                          crystal_size_z=4.0, crystal_size_trans=2.0,
                          crystal_depth=10.0, scanner_radius=160.8748637480274,
                          dets_per_ring=512, num_rings=12, num_doi=1,
                          max_ring_diff=11, min_ang_diff=64, dets_per_block=32)
    ssrb = yrt.SSRB(scanner, yrt.RebinParams(max_ring_diff=-1))
    scanner_2d = ssrb.getScanner2D()
    assert scanner_2d.numRings == 2 * scanner.numRings - 1
    assert scanner_2d.maxRingDiff == 0

    # Plane positions halfway between rings
    lut = scanner.createLUT()
    lut_2d = scanner_2d.createLUT()
    z_rings = lut[::scanner.detsPerRing, 2]
    z_planes = lut_2d[::scanner_2d.detsPerRing, 2]
    np.testing.assert_allclose(z_planes[::2], z_rings, atol=1e-5)
    np.testing.assert_allclose(z_planes[1::2],
                               0.5 * (z_rings[1:] + z_rings[:-1]), atol=1e-5)

    # Counts are kept and each LOR goes to plane r1 + r2
    histo = yrt.Histogram3DOwned(scanner)
    histo.allocate()
    y = np.array(histo, copy=False)
    y[:] = np.random.rand(*y.shape)
    histo_2d = yrt.Histogram3DOwned(scanner_2d)
    histo_2d.allocate()
    histo_2d.clearProjections(0.0)
    ssrb.rebinData(histo, histo_2d)
    y_2d = np.array(histo_2d, copy=False)
    np.testing.assert_allclose(y_2d.sum(), y.sum(), rtol=1e-5)

    d1, d2 = histo.getDetPairFromBinId(12345)
    _, r1, _ = ssrb.getDetectorCoords(d1)
    _, r2, _ = ssrb.getDetectorCoords(d2)
    assert ssrb.getPlane(d1, d2) == r1 + r2

    # Scanner file round trip
    with tempfile.TemporaryDirectory() as tmp_dir:
        fname = os.path.join(tmp_dir, 'scanner_2d.json')
        ssrb.writeRebinnedScanner(fname)
        with open(fname) as fid:
            j = json.load(fid)
        assert j['rebin']['max_ring_diff'] == scanner.maxRingDiff
        scanner_read = yrt.Scanner(fname)
        np.testing.assert_allclose(scanner_read.createLUT(), lut_2d,
                                   atol=1e-5)
        ssrb_read = yrt.SSRB(scanner, scanner_read, yrt.RebinParams())
        ssrb_read.checkRebinnedScannerFile(fname)
