#!/bin/env python

# %% Imports

import os
import sys

fold_py = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, fold_py)

import numpy as np
import pytest

import pyyrtpet as yrt
import helper as _helper

# %% Paths
fold_data = _helper.fold_data
fold_out = _helper.fold_out
fold_bin = _helper.fold_bin

fold_uhr2d = os.path.join(fold_data, "uhr2d")
scanner_path = os.path.join(fold_uhr2d, "UHR2D.json")
fold_uhr2d_ref = os.path.join(fold_uhr2d, "ref")
fold_uhr2d_hbasis = os.path.join(fold_uhr2d, "hbasis")

# %% OSEM reconstruction parameters
OSEM_3D_NUM_ITER = 20
OSEM_4D_NUM_ITER = 10
OSEM_LR_NUM_ITER = 10
OSEM_NUM_SUBSETS = 1
RANK = 5
OSEM_LR_H_NUM_ITER = 3
OSEM_NUM_SUBSETS_H = 10
RANK_UPDATEH = 6


# %% Fixtures


@pytest.fixture(scope="module")
def osem_3d_data():
    scanner = yrt.Scanner(scanner_path)
    dataset = yrt.ListModeLUTOwned(
        scanner, os.path.join(fold_uhr2d, "shepp_logan.lmDat")
    )
    img_params = yrt.ImageParams(os.path.join(fold_uhr2d,
                                              "img_params_2d.json"))
    ref_img = yrt.ImageOwned(
        img_params,
        os.path.join(fold_uhr2d_ref,
                     f"shepp_logan_mlem_lm_it{OSEM_3D_NUM_ITER}.nii.gz"))
    ref_img_np = np.array(ref_img, copy=False)

    return {"scanner": scanner,
            "dataset": dataset,
            "img_params": img_params,
            "ref_img_np": ref_img_np}


@pytest.fixture(scope="module")
def osem_4d_data():
    scanner = yrt.Scanner(scanner_path)
    ref_img_fname = (f"shepp_logan_mlem_lm_it{OSEM_4D_NUM_ITER}_" +
                 f"sub{OSEM_NUM_SUBSETS}.nii.gz")
    ref_img_path = os.path.join(fold_uhr2d_ref, ref_img_fname)
    ref_img_y = yrt.ImageOwned(ref_img_path)
    ref_img_np = np.array(ref_img_y)
    df = yrt.DynamicFraming(os.path.join(fold_uhr2d,
                                         "dynamic_framing_shepp_logan.dyn"))

    dataset = yrt.ListModeLUTOwned(
        scanner, os.path.join(fold_uhr2d, "shepp_logan_dyn.lmDat")
    )
    img_params = yrt.ImageParams(os.path.join(fold_uhr2d,
                                              "img_params_2d_dyn.json"))
    dataset.addDynamicFraming(df)

    return {"scanner": scanner,
            "dataset": dataset,
            "img_params": img_params,
            "ref_img_np": ref_img_np}


@pytest.fixture(scope="module")
def osem_lr_W_data():
    scanner = yrt.Scanner(scanner_path)
    ref_fname_prefix = (
        f"shepp_logan_mlem_lm_lrW_it{OSEM_LR_NUM_ITER}_"
        f"sub{OSEM_NUM_SUBSETS}_r{RANK}"
    )
    ref_img = yrt.ImageOwned(
        os.path.join(fold_uhr2d_ref, f"{ref_fname_prefix}_recon_image.nii.gz"))
    ref_img_np = np.array(ref_img, copy=True)
    Wref = yrt.ImageOwned(
        os.path.join(fold_uhr2d_ref, f"{ref_fname_prefix}_Wref.nii.gz"))
    Wref_np = np.array(Wref, copy=True)
    Hinit_np = np.genfromtxt(os.path.join(fold_uhr2d_ref,
                                           f"{ref_fname_prefix}_Hinit.csv"),
                              delimiter=",",
                              dtype=np.float32)
    df = yrt.DynamicFraming(os.path.join(fold_uhr2d,
                                         "dynamic_framing_shepp_logan.dyn"))

    dataset = yrt.ListModeLUTOwned(
        scanner, os.path.join(fold_uhr2d, "shepp_logan_dyn.lmDat")
    )
    img_params = yrt.ImageParams(os.path.join(fold_uhr2d,
                                              "img_params_2d_dyn.json"))
    img_params.nt = RANK

    dataset.addDynamicFraming(df)

    return {
        "scanner": scanner,
        "dataset": dataset,
        "img_params": img_params,
        "ref_img_np": ref_img_np,
        "Wref_np": Wref_np,
        "Hinit_np": Hinit_np,
    }


@pytest.fixture(scope="module")
def osem_lr_H_data():
    scanner = yrt.Scanner(scanner_path)

    lr_recon_fname_prefix = (
        f"shepp_logan_mlem_lm_lrH_it{OSEM_LR_H_NUM_ITER}_"
        f"sub{OSEM_NUM_SUBSETS_H}_r{RANK_UPDATEH}"
    )

    # Load reference W reconstruction used as the initial estimate
    Hinit_np = np.genfromtxt(os.path.join(
        fold_uhr2d_ref, f"{lr_recon_fname_prefix}_Hinit.csv"),
                             dtype=np.float32, delimiter=',')
    Href_np = np.genfromtxt(os.path.join(
        fold_uhr2d_ref, f"{lr_recon_fname_prefix}_Href.csv"),
                            dtype=np.float32, delimiter=',')

    dataset = yrt.ListModeLUTOwned(
        scanner, os.path.join(fold_uhr2d, "shepp_logan_dyn.lmDat")
    )
    img_params = yrt.ImageParams(os.path.join(fold_uhr2d,
                                              "img_params_2d_dyn.json"))
    img_params.nt = RANK_UPDATEH
    df = yrt.DynamicFraming(os.path.join(fold_uhr2d,
                                         "dynamic_framing_shepp_logan.dyn"))
    dataset.addDynamicFraming(df)

    Winit = yrt.ImageOwned(
        img_params, os.path.join(fold_uhr2d_ref,
                                 f"{lr_recon_fname_prefix}_Winit.nii.gz")
    )
    Winit_np = np.array(Winit, copy=True)

    return {
        "scanner": scanner,
        "dataset": dataset,
        "img_params": img_params,
        "Winit": Winit,
        "Winit_np": Winit_np,
        "Hinit_np": Hinit_np,
        "H_ref": Href_np
    }


# %% Tests


def test_uhr2d_shepp_logan_osem3d(osem_3d_data):
    d = osem_3d_data
    scanner = d["scanner"]
    img_params = d["img_params"]
    ref_img_np = d["ref_img_np"]
    lm = d["dataset"]

    osem = yrt.createOSEM(scanner, use_gpu=True)
    osem.setImageParams(img_params)
    osem.setNumRays(1)
    osem.num_MLEM_iterations = OSEM_3D_NUM_ITER
    osem.num_OSEM_subsets = OSEM_NUM_SUBSETS
    osem.setDataInput(lm)
    [sens_img] = osem.generateSensitivityImages()
    sens_img.writeToFile(os.path.join(
        fold_out, "test_uhr2d_shepp_logan_osem3d_sens_image.nii.gz"))
    osem.setSensitivityImage(sens_img)

    out_img = osem.reconstruct()
    out_img.writeToFile(os.path.join(
        fold_out, "test_uhr2d_shepp_logan_osem3d_recon_image.nii.gz"))

    out_img_np = np.array(out_img, copy=True)
    _helper.assert_allclose_with_threshold(
        out_img_np, ref_img_np, atol=0, rtol=0.01, threshold=1e-5)


def test_uhr2d_shepp_logan_osem4d(osem_4d_data):
    d = osem_4d_data
    scanner = d["scanner"]
    img_params = d["img_params"]
    ref_img_np = d["ref_img_np"]
    lm = d["dataset"]

    osem = yrt.createOSEM(scanner, use_gpu=True)
    osem.setImageParams(img_params)
    osem.setNumRays(1)
    osem.num_MLEM_iterations = OSEM_4D_NUM_ITER
    osem.num_OSEM_subsets = OSEM_NUM_SUBSETS
    osem.setDataInput(lm)
    [sens_img] = osem.generateSensitivityImages()
    sens_img.writeToFile(os.path.join(
        fold_out, "test_uhr2d_shepp_logan_osem4d_sens_image.nii.gz"))
    osem.setSensitivityImage(sens_img)

    out_img = osem.reconstruct()
    out_img.writeToFile(os.path.join(
        fold_out, "test_uhr2d_shepp_logan_osem4d_recon_image.nii.gz"))

    out_img_np = np.array(out_img, copy=True)
    _helper.assert_allclose_with_threshold(
        out_img_np, ref_img_np, atol=0, rtol=0.01, threshold=1e-5
    )


def test_uhr2d_shepp_logan_lrem_updatew(osem_lr_W_data):
    d = osem_lr_W_data
    scanner = d["scanner"]
    img_params = d["img_params"]
    Hinit_np = d["Hinit_np"]
    ref_img_np = d["ref_img_np"]
    Wref_np = d["Wref_np"]
    lm = d["dataset"]

    osem = yrt.createOSEM(scanner, use_gpu=True, is_low_rank=True)
    osem.setImageParams(img_params)
    osem.setProjectorUpdaterType(yrt.UpdaterType.LR)
    osem.setHBasisFromNumpy(Hinit_np)
    np.testing.assert_allclose(osem.getHBasisNumpy(), Hinit_np)
    osem.setNumRays(1)
    osem.num_MLEM_iterations = OSEM_LR_NUM_ITER
    osem.num_OSEM_subsets = OSEM_NUM_SUBSETS
    osem.setDataInput(lm)
    [sens_img] = osem.generateSensitivityImages()
    sens_img.writeToFile(os.path.join(
        fold_out, "test_uhr2d_shepp_logan_lrem_updatew_sens_image.nii.gz"))
    osem.setSensitivityImage(sens_img)

    out_W = osem.reconstruct()
    out_W.writeToFile(os.path.join(
        fold_out, "test_uhr2d_shepp_logan_lrem_updatew_W_image.nii.gz"))

    # Check W
    out_W_np = np.array(out_W, copy=True)
    _helper.assert_allclose_with_threshold(
        out_W_np, Wref_np, atol=0, rtol=2e-2, threshold=1e-6)

    # Check the resulting image
    out_img_np = np.tensordot(Hinit_np.T, out_W_np, (1, 0))

    # Save image
    img_params_full = yrt.ImageParams(img_params)
    img_params_full.nt = Hinit_np.shape[1]
    out_img = yrt.ImageAlias(img_params_full)
    out_img.bind(out_img_np)
    out_img.writeToFile(os.path.join(
        fold_out, "test_uhr2d_shepp_logan_lrem_updatew_recon_image.nii.gz"))

    # Check allclose
    _helper.assert_allclose_with_threshold(
        out_img_np, ref_img_np, atol=0, rtol=2e-2, threshold=1e-5)


def test_uhr2d_shepp_logan_lrem_updateh(osem_lr_H_data):
    """
    LR OSEM with H-update only (W fixed).
    Verifies that W is unchanged and that the updated H matches the CPU
    reference.
    """
    d = osem_lr_H_data
    scanner = d["scanner"]
    img_params = d["img_params"]
    HBasis_np = d["Hinit_np"]
    HBasis_np_orig = np.array(HBasis_np, copy=True)
    Winit = d["Winit"]
    Winit_np = d["Winit_np"]
    lm = d["dataset"]

    osem_H = yrt.createOSEM(scanner, use_gpu=False, is_low_rank=True)
    osem_H.setImageParams(img_params)
    osem_H.setProjectorUpdaterType(yrt.UpdaterType.LR)
    osem_H.setHBasisFromNumpy(HBasis_np)
    osem_H.setUpdateH(True)
    osem_H.setInitialEstimate(Winit)
    osem_H.setNumRays(1)
    osem_H.num_MLEM_iterations = OSEM_LR_H_NUM_ITER
    osem_H.num_OSEM_subsets = OSEM_NUM_SUBSETS_H
    osem_H.setDataInput(lm)
    sens_img = osem_H.generateSensitivityImages()
    osem_H.setSensitivityImage(sens_img[0])

    out_W = osem_H.reconstruct()

    # W must be unchanged after an H-only update
    np.testing.assert_allclose(Winit_np, np.array(out_W, copy=False), rtol=1e-4)
    # H must have changed from the original input
    assert not np.allclose(HBasis_np, HBasis_np_orig)
    # Updated H must match the CPU reference
    np.testing.assert_allclose(HBasis_np, d["H_ref"], rtol=1e-4)

    # Save the resulting image and H matrix
    fname_out_base = "test_uhr2d_shepp_logan_lrem_updateh"
    np.savetxt(os.path.join(fold_out, fname_out_base + '_Hout.csv'),
               HBasis_np, delimiter=',')
    out_img_np = np.tensordot(HBasis_np.T, Winit_np, (1, 0))
    img_params_full = yrt.ImageParams(img_params)
    img_params_full.nt = HBasis_np.shape[1]
    out_img = yrt.ImageAlias(img_params_full)
    out_img.bind(out_img_np)
    out_img.writeToFile(os.path.join(
        fold_out, fname_out_base + "_recon_image.nii.gz"))


# %% Alternating W/H reconstruction


_sens_copies_keep_alive = []


def _make_lrem_alternating(d, use_gpu, H_np, sens_img=None):
    osem = yrt.createOSEM(d["scanner"], use_gpu=use_gpu, is_low_rank=True)
    osem.setImageParams(d["img_params"])
    osem.setProjectorUpdaterType(yrt.UpdaterType.LR)
    osem.setHBasisFromNumpy(H_np)
    osem.setNumRays(1)
    osem.setDataInput(d["dataset"])
    if sens_img is not None:
        # The sensitivity image is scaled in place by 1/num_subsets in
        #  list-mode, so every reconstruction gets its own copy
        sens_copy = yrt.ImageOwned(sens_img.getParams())
        sens_copy.allocate()
        np.array(sens_copy, copy=False)[:] = np.array(sens_img, copy=False)
        osem.setSensitivityImages([sens_copy])
        _sens_copies_keep_alive.append(sens_copy)
    return osem


@pytest.mark.parametrize("use_gpu", [True, False])
@pytest.mark.parametrize("num_w_subsets,num_h_subsets", [(2, 6), (6, 2)])
def test_uhr2d_shepp_logan_lrem_alternating(osem_lr_H_data, use_gpu,
                                            num_w_subsets, num_h_subsets):
    """
    reconstructAlternating must give the same W and H as the Python loop
    alternating reconstruct() calls with setUpdateH(False/True).
    """
    d = osem_lr_H_data
    num_w_iter, num_h_iter, num_outer_iter = 1, 1, 2
    H_start = np.copy(d["Hinit_np"])

    # Sensitivity image
    osem_sens = _make_lrem_alternating(d, use_gpu, np.copy(H_start))
    [sens_img] = osem_sens.generateSensitivityImages()

    # Reference: Python alternation loop
    H_ref = np.copy(H_start)
    W_ref = d["Winit"]
    for _ in range(num_outer_iter):
        osem = _make_lrem_alternating(d, use_gpu, H_ref, sens_img)
        osem.setInitialEstimate(W_ref)
        osem.setUpdateH(False)
        osem.num_OSEM_subsets = num_w_subsets
        osem.num_MLEM_iterations = num_w_iter
        W_ref = osem.reconstruct()
        osem = _make_lrem_alternating(d, use_gpu, H_ref, sens_img)
        osem.setInitialEstimate(W_ref)
        osem.setUpdateH(True)
        osem.num_OSEM_subsets = num_h_subsets
        osem.num_MLEM_iterations = num_h_iter
        W_ref = osem.reconstruct()

    # Single call
    H_new = np.copy(H_start)
    osem = _make_lrem_alternating(d, use_gpu, H_new, sens_img)
    osem.setInitialEstimate(d["Winit"])
    osem.num_MLEM_iterations = num_outer_iter
    W_new = osem.reconstructAlternating(num_w_iterations=num_w_iter,
                                        num_h_subsets=num_h_subsets,
                                        num_h_iterations=num_h_iter,
                                        num_w_subsets=num_w_subsets)
    # User settings are not modified
    assert osem.num_OSEM_subsets == 1
    assert osem.num_MLEM_iterations == num_outer_iter

    # Atomic float accumulation (GPU and CPU) makes the summation order, and
    #  therefore the rounding, vary between runs
    rtol = 2e-3 if use_gpu else 1e-3
    assert not np.allclose(H_new, H_start)
    np.testing.assert_allclose(H_new, H_ref, rtol=rtol, atol=1e-6)
    _helper.assert_allclose_with_threshold(
        np.array(W_new, copy=True), np.array(W_ref, copy=True), atol=0,
        rtol=rtol, threshold=1e-5)


@pytest.mark.parametrize("use_gpu", [True, False])
@pytest.mark.parametrize("h_start_iteration,h_update_interval",
                         [(2, 1), (1, 2), (4, 1)])
def test_uhr2d_shepp_logan_lrem_alternating_h_schedule(
        osem_lr_H_data, use_gpu, h_start_iteration, h_update_interval):
    """
    With an H schedule, reconstructAlternating must give the same W and H as
    the Python loop running the H updates only on the scheduled outer
    iterations (numbered from 1).
    """
    d = osem_lr_H_data
    num_w_subsets, num_h_subsets = 2, 6
    num_w_iter, num_h_iter, num_outer_iter = 1, 1, 3
    H_start = np.copy(d["Hinit_np"])
    scheduled = [k for k in range(1, num_outer_iter + 1)
                 if k >= h_start_iteration and
                 (k - h_start_iteration) % h_update_interval == 0]

    # Sensitivity image
    osem_sens = _make_lrem_alternating(d, use_gpu, np.copy(H_start))
    [sens_img] = osem_sens.generateSensitivityImages()

    # Reference: Python alternation loop with the H schedule
    H_ref = np.copy(H_start)
    W_ref = d["Winit"]
    for k in range(1, num_outer_iter + 1):
        osem = _make_lrem_alternating(d, use_gpu, H_ref, sens_img)
        osem.setInitialEstimate(W_ref)
        osem.setUpdateH(False)
        osem.num_OSEM_subsets = num_w_subsets
        osem.num_MLEM_iterations = num_w_iter
        W_ref = osem.reconstruct()
        if k in scheduled:
            osem = _make_lrem_alternating(d, use_gpu, H_ref, sens_img)
            osem.setInitialEstimate(W_ref)
            osem.setUpdateH(True)
            osem.num_OSEM_subsets = num_h_subsets
            osem.num_MLEM_iterations = num_h_iter
            W_ref = osem.reconstruct()

    # Single call
    H_new = np.copy(H_start)
    osem = _make_lrem_alternating(d, use_gpu, H_new, sens_img)
    osem.setInitialEstimate(d["Winit"])
    osem.num_MLEM_iterations = num_outer_iter
    W_new = osem.reconstructAlternating(num_w_iterations=num_w_iter,
                                        num_h_subsets=num_h_subsets,
                                        num_h_iterations=num_h_iter,
                                        num_w_subsets=num_w_subsets,
                                        h_start_iteration=h_start_iteration,
                                        h_update_interval=h_update_interval)

    rtol = 2e-3 if use_gpu else 1e-3
    if scheduled:
        assert not np.allclose(H_new, H_start)
    else:
        # H never updated
        np.testing.assert_array_equal(H_new, H_start)
    np.testing.assert_allclose(H_new, H_ref, rtol=rtol, atol=1e-6)
    _helper.assert_allclose_with_threshold(
        np.array(W_new, copy=True), np.array(W_ref, copy=True), atol=0,
        rtol=rtol, threshold=1e-5)


@pytest.mark.parametrize("schedule", [{"h_start_iteration": 0},
                                      {"h_update_interval": 0}])
def test_uhr2d_shepp_logan_lrem_alternating_h_schedule_invalid(
        osem_lr_H_data, schedule):
    d = osem_lr_H_data
    osem = _make_lrem_alternating(d, True, np.copy(d["Hinit_np"]))
    [sens_img] = osem.generateSensitivityImages()
    osem.setSensitivityImages([sens_img])
    with pytest.raises(Exception):
        osem.reconstructAlternating(num_w_iterations=1, num_h_subsets=2,
                                    num_h_iterations=1, **schedule)


def test_uhr2d_shepp_logan_lrem_alternating_subsets_conflict(
        osem_lr_H_data):
    d = osem_lr_H_data
    osem = _make_lrem_alternating(d, True, np.copy(d["Hinit_np"]))
    [sens_img] = osem.generateSensitivityImages()
    osem.setSensitivityImages([sens_img])
    osem.num_OSEM_subsets = 3
    with pytest.raises(Exception):
        osem.reconstructAlternating(num_w_iterations=1, num_h_subsets=4,
                                    num_h_iterations=1, num_w_subsets=2)


# %% Single-traversal H-update (GPU)
#  The single-traversal H-update (LREM_GPU::setUseSingleTraversalHUpdate) must
#  give the same H as the projector updater path (forward + backward
#  traversal). Both accumulate in double with atomics in a different order, so
#  only rounding differences are expected


SINGLE_TRAVERSAL_RTOL = 1e-4


def _make_image(img_params, img_np):
    img = yrt.ImageOwned(img_params)
    img.allocate()
    np.array(img, copy=False)[:] = img_np
    return img


def _write_image_psf_2d(fname, sigma_voxels=1.5, kernel_size=7):
    # Separable Gaussian kernel in x and y, identity in z (the UHR2D image
    #  has a single slice). Rows: kernel x, kernel y, kernel z, kernel sizes
    x = np.arange(kernel_size) - kernel_size // 2
    kernel_xy = np.exp(-0.5 * (x / sigma_voxels) ** 2)
    kernel_xy /= kernel_xy.sum()
    kernel_z = np.zeros(kernel_size)
    kernel_z[0] = 1.0
    sizes = np.zeros(kernel_size)
    sizes[:3] = [kernel_size, kernel_size, 1]
    np.savetxt(fname, np.stack([kernel_xy, kernel_xy, kernel_z, sizes]),
               delimiter=",")


def _run_gpu_lrem_updateh(scanner, img_params, dataset, W_img, H_np,
                          sens_img, num_subsets, num_iterations,
                          use_single_traversal, num_rays=1, use_psf=False):
    osem = yrt.createOSEM(scanner, use_gpu=True, is_low_rank=True)
    osem.setImageParams(img_params)
    osem.setProjectorUpdaterType(yrt.UpdaterType.LR)
    osem.setHBasisFromNumpy(H_np)
    osem.setUpdateH(True)
    osem.setInitialEstimate(W_img)
    osem.setNumRays(num_rays)
    if use_psf:
        psf_fname = os.path.join(fold_out, "image_psf_2d_single_traversal.csv")
        _write_image_psf_2d(psf_fname)
        osem.addImagePSF(psf_fname)
    osem.num_MLEM_iterations = num_iterations
    osem.num_OSEM_subsets = num_subsets
    osem.setDataInput(dataset)
    osem.setUseSingleTraversalHUpdate(use_single_traversal)
    assert osem.getUseSingleTraversalHUpdate() == use_single_traversal
    # The sensitivity image is scaled in place by 1/num_subsets in list-mode,
    #  so every reconstruction gets its own copy
    sens_copy = _make_image(sens_img.getParams(),
                            np.array(sens_img, copy=False))
    osem.setSensitivityImages([sens_copy])
    _sens_copies_keep_alive.append(sens_copy)
    out_W = osem.reconstruct()
    return np.array(out_W, copy=True)


def _compare_h_update_paths(scanner, img_params, dataset, W_img, H_start,
                            num_subsets, num_iterations, **kwargs):
    osem_sens = yrt.createOSEM(scanner, use_gpu=True, is_low_rank=True)
    osem_sens.setImageParams(img_params)
    osem_sens.setProjectorUpdaterType(yrt.UpdaterType.LR)
    osem_sens.setHBasisFromNumpy(np.copy(H_start))
    osem_sens.setDataInput(dataset)
    [sens_img] = osem_sens.generateSensitivityImages()

    W_start_np = np.array(W_img, copy=True)
    results = {}
    for use_single_traversal in (False, True):
        H_np = np.copy(H_start)
        out_W_np = _run_gpu_lrem_updateh(
            scanner, img_params, dataset, W_img, H_np, sens_img,
            num_subsets, num_iterations, use_single_traversal, **kwargs)
        # W must be unchanged after an H-only update
        np.testing.assert_allclose(out_W_np, W_start_np, rtol=1e-6)
        results[use_single_traversal] = H_np

    H_updater = results[False]
    H_single = results[True]
    assert not np.allclose(H_single, H_start)
    np.testing.assert_allclose(H_single, H_updater,
                               rtol=SINGLE_TRAVERSAL_RTOL,
                               atol=1e-6 * np.abs(H_updater).max())


@pytest.mark.parametrize("num_subsets,num_iterations,num_rays,use_psf",
                         [(1, 1, 1, False), (10, 2, 1, False),
                          (1, 1, 3, False), (3, 1, 1, True)])
def test_uhr2d_shepp_logan_lrem_updateh_single_traversal(
        osem_lr_H_data, num_subsets, num_iterations, num_rays, use_psf):
    d = osem_lr_H_data
    _compare_h_update_paths(d["scanner"], d["img_params"], d["dataset"],
                            d["Winit"], d["Hinit_np"], num_subsets,
                            num_iterations, num_rays=num_rays,
                            use_psf=use_psf)


def test_uhr2d_shepp_logan_lrem_updateh_single_traversal_reference(
        osem_lr_H_data):
    """
    The single-traversal GPU H-update must match the CPU reference H
    """
    d = osem_lr_H_data
    osem = yrt.createOSEM(d["scanner"], use_gpu=True, is_low_rank=True)
    osem.setImageParams(d["img_params"])
    osem.setProjectorUpdaterType(yrt.UpdaterType.LR)
    osem.setDataInput(d["dataset"])
    osem.setHBasisFromNumpy(np.copy(d["Hinit_np"]))
    [sens_img] = osem.generateSensitivityImages()

    H_np = np.copy(d["Hinit_np"])
    _run_gpu_lrem_updateh(d["scanner"], d["img_params"], d["dataset"],
                          d["Winit"], H_np, sens_img, OSEM_NUM_SUBSETS_H,
                          OSEM_LR_H_NUM_ITER, True)
    np.testing.assert_allclose(H_np, d["H_ref"], rtol=1e-4)


@pytest.mark.parametrize("rank", [2, 12, 20, 21])
def test_uhr2d_shepp_logan_lrem_updateh_single_traversal_ranks(
        osem_lr_H_data, rank):
    """
    Generic and unrolled LR updaters (ranks 8 to 20 are unrolled), largest
    supported rank (20), and fallback to the updater path (21)
    """
    d = osem_lr_H_data
    rng = np.random.default_rng(rank)
    Winit_np = d["Winit_np"]
    Hinit_np = d["Hinit_np"]
    rank_init = Hinit_np.shape[0]

    img_params = yrt.ImageParams(d["img_params"])
    img_params.nt = rank
    W_np = np.stack([Winit_np[r % rank_init] * (0.5 + rng.random())
                     for r in range(rank)]).astype(np.float32)
    H_np = np.stack([Hinit_np[r % rank_init] * (0.5 + rng.random())
                     for r in range(rank)]).astype(np.float32)
    W_img = _make_image(img_params, W_np)

    _compare_h_update_paths(d["scanner"], img_params, d["dataset"], W_img,
                            H_np, 4, 1)


@pytest.fixture(scope="module")
def osem_lr_H_many_frames_data(osem_lr_H_data):
    """
    Short frames (1 ms) that do not cover the whole acquisition: events
    outside of the framing (frame -1), and many frames per warp when
    using many subsets
    """
    d = osem_lr_H_data
    dataset = yrt.ListModeLUTOwned(
        d["scanner"], os.path.join(fold_uhr2d, "shepp_logan_dyn.lmDat"))
    frame_start_ms = 1000
    frame_stop_ms = 9000
    frame_timestamps = np.arange(frame_start_ms, frame_stop_ms + 1,
                                 dtype=np.uint32)
    dataset.addDynamicFraming(yrt.DynamicFraming(frame_timestamps))
    num_frames = dataset.getNumDynamicFrames()
    assert num_frames == frame_stop_ms - frame_start_ms

    # Initial H interpolated (nearest) from the 500 ms frames of Hinit
    Hinit_np = d["Hinit_np"]
    original_frame_duration_ms = 500
    frame_ms = frame_timestamps[:-1]
    original_frame = np.minimum(frame_ms // original_frame_duration_ms,
                                Hinit_np.shape[1] - 1)
    H_np = (Hinit_np[:, original_frame] /
            original_frame_duration_ms).astype(np.float32)
    return {"dataset": dataset, "H_np": np.ascontiguousarray(H_np)}


@pytest.mark.parametrize("num_subsets", [1, 100])
def test_uhr2d_shepp_logan_lrem_updateh_single_traversal_many_frames(
        osem_lr_H_data, osem_lr_H_many_frames_data, num_subsets):
    d = osem_lr_H_data
    d_frames = osem_lr_H_many_frames_data
    _compare_h_update_paths(d["scanner"], d["img_params"],
                            d_frames["dataset"], d["Winit"],
                            d_frames["H_np"], num_subsets, 1)


# %% Stored H projections (GPU)
#  With the stored H projections (LREM_GPU::setUseStoredHProjections), the
#  H-update phases of reconstructAlternating must give the same W and H as with
#  the single-traversal H-update. The forward values are summed in a different
#  order (sum_r H_r d_r instead of sum_j a_j sum_r H_r W_rj), so only rounding
#  differences are expected

STORED_H_RTOL = 1e-4
_stored_h_reference_cache = {}


@pytest.fixture(scope="module")
def stored_h_sens_img(osem_lr_H_data):
    d = osem_lr_H_data
    osem_sens = _make_lrem_alternating(d, True, np.copy(d["Hinit_np"]))
    [sens_img] = osem_sens.generateSensitivityImages()
    return sens_img


def _frame_first_bins(dataset):
    # First event of every frame (binary search), for a framing that covers
    #  all the events
    num_events = dataset.count()
    num_frames = dataset.getNumDynamicFrames()
    assert dataset.getDynamicFrame(0) == 0
    assert dataset.getDynamicFrame(num_events - 1) == num_frames - 1
    first_bins = []
    for t in range(num_frames):
        lo, hi = 0, num_events
        while lo < hi:
            mid = (lo + hi) // 2
            if dataset.getDynamicFrame(mid) < t:
                lo = mid + 1
            else:
                hi = mid
        first_bins.append(lo)
    return np.array(first_bins + [num_events], dtype=np.int64)


def _expected_stored_h_chunks(frame_sizes, capacity):
    # Greedy frame-aligned packing (LREM_GPU::planHPhaseChunks) for contiguous
    #  frames. Returns the number of chunks and of partially stored frames
    num_chunks, num_partial_frames, num_in_chunk = 0, 0, None
    for frame_size in frame_sizes:
        if frame_size == 0:
            continue
        if num_in_chunk is not None and num_in_chunk + frame_size > capacity:
            num_chunks += 1
            num_in_chunk = None
        num_in_chunk = frame_size + (num_in_chunk or 0)
        if num_in_chunk > capacity:
            num_chunks += 1
            num_partial_frames += 1
            num_in_chunk = None
    if num_in_chunk is not None:
        num_chunks += 1
    return num_chunks, num_partial_frames


def _run_gpu_lrem_alternating(d, dataset, H_np, sens_img, num_w_subsets,
                              num_h_subsets, num_h_iterations, use_stored,
                              max_events=-1, use_psf=False,
                              num_outer_iterations=2):
    osem = yrt.createOSEM(d["scanner"], use_gpu=True, is_low_rank=True)
    osem.setImageParams(d["img_params"])
    osem.setProjectorUpdaterType(yrt.UpdaterType.LR)
    osem.setHBasisFromNumpy(H_np)
    osem.setNumRays(1)
    osem.setDataInput(dataset)
    osem.setInitialEstimate(d["Winit"])
    if use_psf:
        psf_fname = os.path.join(fold_out, "image_psf_2d_stored_h.csv")
        _write_image_psf_2d(psf_fname)
        osem.addImagePSF(psf_fname)
    osem.setUseStoredHProjections(use_stored)
    assert osem.getUseStoredHProjections() == use_stored
    osem.setStoredHProjectionsMaxEvents(max_events)
    assert osem.getStoredHProjectionsMaxEvents() == max_events
    sens_copy = _make_image(sens_img.getParams(),
                            np.array(sens_img, copy=False))
    osem.setSensitivityImages([sens_copy])
    _sens_copies_keep_alive.append(sens_copy)
    osem.num_MLEM_iterations = num_outer_iterations
    W = osem.reconstructAlternating(num_w_iterations=1,
                                    num_h_subsets=num_h_subsets,
                                    num_h_iterations=num_h_iterations,
                                    num_w_subsets=num_w_subsets)
    return np.array(W, copy=True), osem


def _compare_stored_h(d, dataset_key, dataset, H_start, sens_img,
                      num_h_subsets, num_h_iterations, max_events,
                      use_psf=False, num_w_subsets=2):
    # Reference: single-traversal H-update (shared between capacities)
    ref_key = (dataset_key, num_w_subsets, num_h_subsets, num_h_iterations,
               use_psf)
    if ref_key not in _stored_h_reference_cache:
        H_ref = np.copy(H_start)
        W_ref, osem_ref = _run_gpu_lrem_alternating(
            d, dataset, H_ref, sens_img, num_w_subsets, num_h_subsets,
            num_h_iterations, False, use_psf=use_psf)
        assert not osem_ref.getLastHPhaseUsedStoredProjections()
        _stored_h_reference_cache[ref_key] = (W_ref, H_ref)
    W_ref, H_ref = _stored_h_reference_cache[ref_key]

    H_new = np.copy(H_start)
    W_new, osem = _run_gpu_lrem_alternating(
        d, dataset, H_new, sens_img, num_w_subsets, num_h_subsets,
        num_h_iterations, True, max_events=max_events, use_psf=use_psf)
    assert osem.getLastHPhaseUsedStoredProjections()

    assert not np.allclose(H_new, H_start)
    np.testing.assert_allclose(H_new, H_ref, rtol=STORED_H_RTOL,
                               atol=1e-6 * np.abs(H_ref).max())
    _helper.assert_allclose_with_threshold(W_new, W_ref, atol=0,
                                           rtol=STORED_H_RTOL,
                                           threshold=1e-5)
    return osem


@pytest.mark.parametrize("capacity,num_h_subsets,num_h_iterations",
                         [("auto", 1, 1), ("auto", 3, 5), ("auto", 100, 1),
                          ("zero", 3, 1), ("one", 1, 1),
                          ("half_frame", 3, 5), ("exact_frame", 3, 1),
                          ("one_and_half_frames", 1, 5),
                          ("two_and_half_frames", 100, 1)])
def test_uhr2d_shepp_logan_lrem_alternating_stored_h(
        osem_lr_H_data, stored_h_sens_img, capacity, num_h_subsets,
        num_h_iterations):
    """
    Frame-aligned chunks, and partially stored frames when a frame is larger
    than the store (forced capacity)
    """
    d = osem_lr_H_data
    dataset = d["dataset"]
    frame_sizes = np.diff(_frame_first_bins(dataset))
    largest_frame = int(frame_sizes.max())
    max_events = {"auto": -1, "zero": 0, "one": 1,
                  "half_frame": largest_frame // 2,
                  "exact_frame": largest_frame,
                  "one_and_half_frames": largest_frame * 3 // 2,
                  "two_and_half_frames": largest_frame * 5 // 2}[capacity]

    osem = _compare_stored_h(d, "default", dataset, d["Hinit_np"],
                             stored_h_sens_img, num_h_subsets,
                             num_h_iterations, max_events)

    if capacity == "auto":
        # The test data (6e7 events, 32 bytes each) fits in the store
        expected = (1, 0)
    else:
        expected = _expected_stored_h_chunks(frame_sizes, max_events)
    assert (osem.getLastHPhaseNumChunks(),
            osem.getLastHPhaseNumPartialFrames()) == expected


def test_uhr2d_shepp_logan_lrem_alternating_stored_h_psf(osem_lr_H_data,
                                                         stored_h_sens_img):
    d = osem_lr_H_data
    _compare_stored_h(d, "default", d["dataset"], d["Hinit_np"],
                      stored_h_sens_img, 3, 2, -1, use_psf=True)


@pytest.mark.parametrize("max_events,num_h_subsets",
                         [(-1, 1), (-1, 100), (50000, 3), (2500, 2)])
def test_uhr2d_shepp_logan_lrem_alternating_stored_h_many_frames(
        osem_lr_H_data, osem_lr_H_many_frames_data, stored_h_sens_img,
        max_events, num_h_subsets):
    """
    Short frames (1 ms) with events outside of the framing: many frames per
    chunk, many chunks, or only partially stored frames
    """
    d = osem_lr_H_data
    d_frames = osem_lr_H_many_frames_data
    osem = _compare_stored_h(d, "many_frames", d_frames["dataset"],
                             d_frames["H_np"], stored_h_sens_img,
                             num_h_subsets, 1, max_events)
    num_chunks = osem.getLastHPhaseNumChunks()
    num_partial_frames = osem.getLastHPhaseNumPartialFrames()
    if max_events < 0:
        assert (num_chunks, num_partial_frames) == (1, 0)
    elif max_events == 50000:
        # Several frames per chunk
        assert num_partial_frames == 0
        assert 1 < num_chunks < d_frames["dataset"].getNumDynamicFrames()
    else:
        # Every frame (about 6000 events) is larger than the store
        assert num_partial_frames == d_frames["dataset"].getNumDynamicFrames()


# %% Frames of different durations (GPU)


def test_uhr2d_shepp_logan_lrem_updateh_uneven_frame_durations(
        osem_lr_H_data, stored_h_sens_img):
    """
    The single-traversal and stored H-updates must include the frame
    durations, as the projector updater path does
    """
    d = osem_lr_H_data
    dataset = yrt.ListModeLUTOwned(
        d["scanner"], os.path.join(fold_uhr2d, "shepp_logan_dyn.lmDat"))
    frame_timestamps = np.array([0, 500, 1000, 2000, 4000, 9000],
                                dtype=np.uint32)
    dataset.addDynamicFraming(yrt.DynamicFraming(frame_timestamps))
    num_frames = dataset.getNumDynamicFrames()
    assert num_frames == len(frame_timestamps) - 1
    H_np = np.ascontiguousarray(d["Hinit_np"][:, :num_frames])
    assert H_np.shape[1] == num_frames

    # Updater path against single-traversal path
    _compare_h_update_paths(d["scanner"], d["img_params"], dataset,
                            d["Winit"], H_np, 3, 2)
    # Single-traversal path against stored H projections
    _compare_stored_h(d, "uneven_frames", dataset, H_np, stored_h_sens_img,
                      3, 2, -1)
