"""3D FBP reconstruction for Sinogram3D using the exact Colsher (1980) filter.

Algorithm
---------
For each sinogram segment (group of planes at the same axial inclination β):

1. For each view angle φ, assemble the 2-D array [num_planes × numR] of
   radial profiles across all axial planes in the segment.
2. Apply the exact 2-D Colsher filter in (ρ_r, ρ_z) Fourier space
   (Colsher 1980, eq. 17).  The filter accounts for the segment inclination
   β and the scanner acceptance angle ψ.
3. Backproject each filtered plane into every image z-slice it spans, then
   normalise per slice by the number of contributing planes.

The Colsher inverse filter (Colsher 1980, eq. 16; Defrise & Kinahan 1998,
eq. 2.30) in 3-D Fourier space is::

    H⁻¹(s, Θ) = ψ s / arcsin(sin ψ / |sin Θ|)   |Θ| > ψ
               = 2ψ s / π                          |Θ| ≤ ψ

where Θ is the polar angle of the frequency from the z-axis and ψ is the
scanner acceptance angle: arctan(maxRingDiff × ring_pitch / (2R)).

Defrise & Kinahan (eq. 2.29–2.30) derive the same filter using the
elevation angle from the equatorial plane and show that the proper weight
for averaging redundant projections at different inclinations θ is
cos θ / √(cos² ψ_f − sin² θ), where ψ_f is the frequency elevation.
This weighting is already encoded by the β-dependence of the 2-D slice:

    H_β⁻¹(ρ, α) = ψρ / arcsin(sin ψ / √q)   q > sin²ψ
                 = 2ψρ / π                    q ≤ sin²ψ

where ρ = √(ρ_r² + ρ_z²) and q = (ρ_z² + ρ_r² sin²β) / ρ² (eq. 17).

Pre-corrections
---------------
Optional corrections applied to the sinogram before filtering::

    corrected(b) = (prompts(b) − randoms(b) − scatter(b))
                   / norm(b) × exp(∫ μ dl · mu_scale)

- **norm** — sensitivity / normalisation (any ``Histogram``).
- **randoms** — random coincidences estimate (any ``Histogram``).
- **scatter** — scatter estimate (``ScatterSpace``), interpolated per LOR.
- **mu_image** — attenuation map (NIfTI ``Image``); line integrals computed
  with the Siddon projector.

Usage as a script
-----------------
::

    python fbp3d.py \\
        --scanner myscanner.json \\
        --input   scan_frame000.sino \\
        --output  image_frame000.rawd \\
        --image_size 200 \\
        --fov 400 \\
        --window hann \\
        --norm norm.h33 --norm_format H33 \\
        --randoms randoms.rh --randoms_format RH \\
        --scatter scatter.ss --scatter_format SCS \\
        --mu mu.nii --mu_scale 0.1
"""

import argparse
import sys
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# Lazy pyyrtpet import — allows importing this module without pyyrtpet
# installed (e.g. for unit-testing the pure-numpy helpers).
# ---------------------------------------------------------------------------

_yrt_module = None


def _get_yrt():
    """Return the pyyrtpet module, importing it on first call."""
    global _yrt_module
    if _yrt_module is not None:
        return _yrt_module
    try:
        from . import pyyrtpet as m
        _yrt_module = m
        return m
    except (ImportError, AttributeError):
        pass
    # Fallback: scan for the .so next to this file
    import importlib.util
    import pathlib
    _so = next(
        pathlib.Path(__file__).parent.glob('pyyrtpet*.so'), None)
    if _so is None:
        raise ImportError(
            'Cannot find pyyrtpet.so — add the build/pyyrtpet directory '
            'to PYTHONPATH.')
    spec = importlib.util.spec_from_file_location('pyyrtpet', _so)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load module spec from {_so}')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    _yrt_module = m
    return m

# ---------------------------------------------------------------------------
# Colsher 2-D filter
# ---------------------------------------------------------------------------

_WINDOWS = ('none', 'hann', 'hamming')


def colsher_filter_2d(sino_seg_phi, r_step, z_step, beta, psi,
                      window='hann'):
    """Apply the exact Colsher (1980) 2-D filter to one (segment, phi) pair.

    Parameters
    ----------
    sino_seg_phi : numpy.ndarray, shape [num_planes, numR]
        Radial profiles for all axial planes in one segment at one view
        angle.
    r_step : float
        Radial bin width in mm.
    z_step : float
        Axial spacing between consecutive planes in this segment (ring
        pitch) in mm.
    beta : float
        Segment inclination angle in radians.
    psi : float
        Scanner acceptance angle in radians (max inclination accepted).
    window : {'none', 'hann', 'hamming'}
        Apodisation window applied radially in 2-D Fourier space.

    Returns
    -------
    numpy.ndarray, shape [num_planes, numR], float32
    """
    if window not in _WINDOWS:
        raise ValueError(
            f'window must be one of {_WINDOWS}, got {window!r}')

    nz, nr = sino_seg_phi.shape
    nz_fft = max(int(2 ** np.ceil(np.log2(max(2 * nz - 1, 1)))), 8)
    nr_fft = max(int(2 ** np.ceil(np.log2(max(2 * nr - 1, 1)))), 8)

    spec = np.fft.rfft2(
        sino_seg_phi.astype(np.float64), s=(nz_fft, nr_fft))

    freq_r = np.fft.rfftfreq(nr_fft, d=r_step)   # [nr_fft//2+1], cyc/mm
    freq_z = np.fft.fftfreq(nz_fft, d=z_step)    # [nz_fft], cyc/mm

    rho_r = freq_r[np.newaxis, :]                  # [1, nr_fft//2+1]
    rho_z = freq_z[:, np.newaxis]                  # [nz_fft, 1]
    rho2  = rho_r ** 2 + rho_z ** 2
    rho   = np.sqrt(rho2)

    sin_psi  = np.sin(psi)
    sin2_psi = sin_psi ** 2
    sin2_b   = np.sin(beta) ** 2

    # q = sin²α + cos²α sin²β = (ρ_z² + ρ_r² sin²β) / ρ²
    # At DC (rho=0) set q = sin²β (places it in region II, filter → 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        q = np.where(
            rho2 > 0,
            (rho_z ** 2 + rho_r ** 2 * sin2_b) / rho2,
            sin2_b)

    sqrt_q = np.sqrt(np.maximum(q, 0.0))
    # Clamp ratio to [0, 1] so arcsin is always valid.  Use np.divide with
    # out/where to avoid divide-by-zero warnings at sqrt_q == 0 elements.
    ratio = np.divide(sin_psi, sqrt_q,
                      out=np.zeros_like(sqrt_q), where=sqrt_q > 0)
    ratio = np.minimum(ratio, 1.0)

    # Region I  (q > sin²ψ): ψ ρ / arcsin(sin ψ / √q)
    arcsin_r = np.where(ratio > 0, np.arcsin(ratio), 1.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        filt_I = np.where(arcsin_r > 0, psi * rho / arcsin_r, rho)
    # Region II (q ≤ sin²ψ): 2ψ ρ / π
    filt_II = 2.0 * psi * rho / np.pi

    filt = np.where(q > sin2_psi, filt_I, filt_II)
    filt = np.where(rho2 > 0, filt, 0.0)   # zero DC

    # Apodisation: 2-D radial window up to Nyquist in the radial direction
    if window in ('hann', 'hamming'):
        rho_z_nyq = 1.0 / (2.0 * z_step) if z_step > 0 else 0.0
        rho_max = max(float(freq_r[-1]), rho_z_nyq, 1e-30)
        t = np.minimum(rho / rho_max, 1.0)
        if window == 'hann':
            win = 0.5 * (1.0 + np.cos(np.pi * t))
        else:
            win = 0.54 + 0.46 * np.cos(np.pi * t)
        filt *= win

    out = np.fft.irfft2(spec * filt, s=(nz_fft, nr_fft))
    return out[:nz, :nr].astype(np.float32)


# ---------------------------------------------------------------------------
# 2-D backprojection
# ---------------------------------------------------------------------------


def backproject_2d(sino_filt, phi_arr, r_arr, image_size, pixel_size):
    """Backproject a filtered 2-D sinogram into a square transaxial image.

    Parameters
    ----------
    sino_filt : numpy.ndarray, shape [numPhi, numR]
    phi_arr : numpy.ndarray, shape [numPhi]
        View angles in radians.
    r_arr : numpy.ndarray, shape [numR]
        Radial offset values in mm.
    image_size : int
        Number of pixels along each side.
    pixel_size : float
        Pixel size in mm.

    Returns
    -------
    numpy.ndarray, shape [image_size, image_size], float32
    """
    n       = image_size
    r_step  = r_arr[1] - r_arr[0]
    r_min   = r_arr[0]
    num_r   = len(r_arr)
    num_phi = len(phi_arr)

    half   = (n / 2.0 - 0.5) * pixel_size
    coords = np.linspace(-half, half, n, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)   # [n, n]

    img = np.zeros((n, n), dtype=np.float32)

    for i in range(num_phi):
        phi   = phi_arr[i]
        r_proj = -xx * np.sin(phi) + yy * np.cos(phi)
        r_idx  = (r_proj - r_min) / r_step
        r_lo   = np.floor(r_idx).astype(np.int32)
        r_frac = (r_idx - r_lo).astype(np.float32)
        valid  = (r_lo >= 0) & (r_lo < num_r - 1)
        r_lo_c = np.clip(r_lo, 0, num_r - 2)
        row    = sino_filt[i]
        vals   = (1.0 - r_frac) * row[r_lo_c] + r_frac * row[r_lo_c + 1]
        vals[~valid] = 0.0
        img += vals

    img *= np.pi / num_phi   # discrete approximation of ∫₀^π dφ
    return img


# ---------------------------------------------------------------------------
# Correction helpers
# ---------------------------------------------------------------------------


def _histogram_to_sino_arr(histo, sino_params):
    """Convert a Histogram (or Histogram3D or Sinogram3D) to a
    [numZ, numPhi, numR] array.

    If ``histo`` is already a ``Sinogram3D`` (e.g. loaded from a .sino file
    with ``openProjectionData``), its numpy buffer is returned directly.
    This avoids calling ``Sinogram3D::getLOR`` which does a phmap inverse
    lookup that fails for bins outside the scanner minAngDiff range.
    """
    yrt = _get_yrt()
    if isinstance(histo, yrt.Sinogram3D):
        return np.asarray(histo)[0].copy()
    if isinstance(histo, yrt.Histogram3D):
        h3d = histo
    else:
        h3d = yrt.convertToHistogram3D(histo)
    sino_corr = yrt.sinoFromHistogram3D(h3d, sino_params)
    return np.asarray(sino_corr)[0].copy()


def _scatter_to_sino_arr(scatter, sino, num_z, num_phi, num_r):
    """Interpolate a ScatterSpace onto the Sinogram3D grid.

    For each sinogram bin the LOR is retrieved, converted to ScatterSpace
    cylindrical coordinates, and tri-linearly interpolated.  This is an
    O(numZ × numPhi × numR) Python loop — it may be slow for large sinograms.

    Parameters
    ----------
    scatter : ScatterSpace
    sino : Sinogram3D
    num_z, num_phi, num_r : int

    Returns
    -------
    numpy.ndarray, shape [num_z, num_phi, num_r], float32
    """
    yrt = _get_yrt()
    scatter_arr = np.zeros((num_z, num_phi, num_r), dtype=np.float32)
    pos = yrt.ScatterSpacePosition()
    pos.tof_ps = 0.0
    for b in range(num_z * num_phi * num_r):
        lor = sino.getLOR(b)
        coords = scatter.computeCylindricalCoordinates(lor)
        # coords = (planePosition1, angle1, planePosition2, angle2)
        pos.planePosition1 = coords[0]
        pos.angle1 = coords[1]
        pos.planePosition2 = coords[2]
        pos.angle2 = coords[3]
        scatter_arr.flat[b] = scatter.getLinearInterpolationValue(pos)
    return scatter_arr


def _acf_from_mu(mu_image, scanner, sino, use_gpu=False):
    """Forward-project a mu-map to produce a line-integral sinogram.

    Projects directly into a ``Sinogram3DOwned`` matching the reference
    sinogram geometry.  ``Sinogram3D::getLOR`` uses ``getDetPairApprox``
    (a pure geometric calculation), so it is safe for all sinogram bins
    including those outside the scanner's minAngDiff range.  This avoids the
    full Histogram3D (all scanner LORs) which is much larger and slow.

    Parameters
    ----------
    mu_image : Image
        Attenuation map in image units (e.g. cm⁻¹ or mm⁻¹).
    scanner : Scanner
    sino : Sinogram3D
        Reference sinogram (geometry only; its data are not used).
    use_gpu : bool
        Forward-project on GPU (requires CUDA build).

    Returns
    -------
    numpy.ndarray, shape [numZ, numPhi, numR], float32
        Line integrals ∫ μ dl in image units × mm.
    """
    yrt = _get_yrt()
    params = sino.getParams()
    sino_out = yrt.Sinogram3DOwned(scanner, params)
    sino_out.allocate()
    sino_out.clearProjections(0.0)
    yrt.forwProject(scanner, mu_image, sino_out, use_gpu=use_gpu)
    return np.asarray(sino_out)[0].copy()


def precorrect_sinogram(sino, scanner, norm=None, randoms=None,
                        scatter=None, mu_image=None, mu_scale=1.0,
                        use_gpu=False, verbose=False):
    """Apply pre-corrections to a sinogram before 3-D FBP.

    Returns a corrected float32 array of shape [numZ, numPhi, numR]
    computed as::

        (prompts − randoms − scatter) / norm × exp(∫μ dl · mu_scale)

    Any correction not supplied is skipped.

    Parameters
    ----------
    sino : Sinogram3D
        Raw prompt sinogram.
    scanner : Scanner
    norm : Histogram or None
        Sensitivity / normalisation histogram (any ``Histogram`` subclass).
    randoms : Histogram or None
        Randoms estimate (any ``Histogram`` subclass).
    scatter : ScatterSpace or None
        Scatter estimate.  Interpolated per LOR; may be slow for large
        sinograms.
    mu_image : Image or None
        Attenuation map.  Forward-projected with Siddon to get ACF.
    mu_scale : float
        Converts mu image values to mm⁻¹ (e.g. 0.1 for cm⁻¹ input).
    use_gpu : bool
        Use GPU Siddon for mu forward projection (requires CUDA build).
    verbose : bool

    Returns
    -------
    numpy.ndarray, shape [numZ, numPhi, numR], float32
    """
    num_z   = int(sino.numZ)
    num_phi = int(sino.numPhi)
    num_r   = int(sino.numR)
    params  = sino.getParams()

    arr = np.asarray(sino)[0].copy().astype(np.float32)

    if randoms is not None:
        if verbose:
            print('  pre-correction: subtracting randoms', flush=True)
        rand_arr = _histogram_to_sino_arr(randoms, params)
        arr -= rand_arr

    if scatter is not None:
        if verbose:
            print('  pre-correction: subtracting scatter', flush=True)
        yrt = _get_yrt()
        if isinstance(scatter, yrt.ScatterSpace):
            sc_arr = _scatter_to_sino_arr(
                scatter, sino, num_z, num_phi, num_r)
        else:
            sc_arr = _histogram_to_sino_arr(scatter, params)
        arr -= sc_arr

    if norm is not None:
        if verbose:
            print('  pre-correction: dividing by norm', flush=True)
        norm_arr = _histogram_to_sino_arr(norm, params)
        valid = norm_arr > 0
        arr[valid] /= norm_arr[valid]
        arr[~valid] = 0.0

    if mu_image is not None:
        if verbose:
            print('  pre-correction: computing attenuation (Siddon)',
                  flush=True)
        li_arr = _acf_from_mu(mu_image, scanner, sino, use_gpu=use_gpu)
        arr *= np.exp(li_arr * float(mu_scale))

    return arr


# ---------------------------------------------------------------------------
# Full 3-D FBP
# ---------------------------------------------------------------------------


def fbp3d(sino, scanner, image_size=None, fov=None, window='hann',
          norm=None, randoms=None, scatter=None, mu_image=None,
          mu_scale=1.0, use_gpu=False, verbose=False):
    """Reconstruct a 3-D image from a Sinogram3D using 3-D FBP.

    Uses the exact Colsher (1980) 2-D filter.  Each segment (group of
    planes sharing the same axial inclination β) is filtered jointly across
    its axial dimension before backprojection.

    Optional pre-corrections are applied before filtering.  See
    :func:`precorrect_sinogram` for the correction formula.

    Parameters
    ----------
    sino : Sinogram3D
        Fully allocated sinogram.  Only TOF bin 0 is used.
    scanner : Scanner
    image_size : int, optional
        Transaxial image size in pixels (default: ``sino.numR``).
    fov : float, optional
        Transaxial FOV diameter in mm (default: ``2 * scanner.scannerRadius``).
    window : str
        Apodisation window: ``'none'``, ``'hann'``, ``'hamming'``.
    norm : Histogram or None
        Sensitivity / normalisation histogram.
    randoms : Histogram or None
        Randoms estimate histogram.
    scatter : ScatterSpace or None
        Scatter estimate.
    mu_image : Image or None
        Attenuation map (NIfTI Image); line integrals computed with Siddon.
    mu_scale : float
        Scale factor converting mu image units to mm⁻¹ (default 1.0).
    use_gpu : bool
        Use GPU Siddon for mu forward projection (requires CUDA build).
    verbose : bool

    Returns
    -------
    numpy.ndarray, shape [numRings, image_size, image_size], float32
        Reconstructed volume (axial × y × x).
    """
    num_r     = int(sino.numR)
    num_rings = int(scanner.numRings)
    num_z     = int(sino.numZ)
    num_phi   = int(sino.numPhi)

    if image_size is None:
        image_size = num_r
    if fov is None:
        fov = 2.0 * float(scanner.scannerRadius)

    pixel_size = fov / image_size
    r_step     = (float(sino.getR(1) - sino.getR(0))
                  if num_r > 1 else fov / num_r)
    dets_per_ring = int(scanner.detsPerRing)
    z_rings = np.array([scanner.getDetectorPos(r * dets_per_ring).z
                        for r in range(num_rings)], dtype=np.float32)
    ring_pitch = (float(z_rings[-1] - z_rings[0]) / (num_rings - 1)
                  if num_rings > 1 else float(scanner.axialFOV))
    scanner_r  = float(scanner.scannerRadius)

    # Scanner acceptance angle ψ: inclination of the most oblique segment
    max_ring_diff = int(sino.getParams().maxRingDiff)
    psi = np.arctan2(max_ring_diff * ring_pitch, 2.0 * scanner_r)

    phi_arr = np.array(
        [sino.getPhi(i) for i in range(num_phi)], dtype=np.float32)
    r_arr = np.array(
        [sino.getR(i) for i in range(num_r)], dtype=np.float32)

    # Apply pre-corrections, or just copy the TOF-0 slice
    need_corrections = any(
        x is not None for x in (norm, randoms, scatter, mu_image))
    if need_corrections:
        if verbose:
            print('Applying pre-corrections…', flush=True)
        arr = precorrect_sinogram(
            sino, scanner,
            norm=norm, randoms=randoms, scatter=scatter,
            mu_image=mu_image, mu_scale=mu_scale,
            use_gpu=use_gpu, verbose=verbose)
    else:
        arr = np.asarray(sino)[0].copy()   # [numZ, numPhi, numR], float32

    # Collect ring pairs once
    ring_pairs = [
        (int(sino.getRingPair(iz)[0]), int(sino.getRingPair(iz)[1]))
        for iz in range(num_z)]

    # Group planes by signed ring diff (z2 - z1) to form segments with
    # uniform axial spacing.  Segments ±s are kept separate.
    groups = defaultdict(list)
    for iz, (z1, z2) in enumerate(ring_pairs):
        groups[z2 - z1].append((iz, z1, z2))
    for d in groups:
        groups[d].sort(key=lambda t: t[1] + t[2])   # sort by z_mid

    if verbose:
        print(
            f'3D FBP (Colsher): {num_z} planes, '
            f'{len(groups)} segments, ψ={np.degrees(psi):.1f}°',
            flush=True)

    # Phase 1 — apply 2-D Colsher filter per (segment, view angle)
    for d_signed, plane_list in sorted(groups.items()):
        beta       = np.arctan2(
            abs(d_signed) * ring_pitch, 2.0 * scanner_r)
        iz_indices = [t[0] for t in plane_list]
        num_seg    = len(iz_indices)

        for i_phi in range(num_phi):
            seg_phi = arr[iz_indices, i_phi, :]   # [num_seg, num_r]
            arr[iz_indices, i_phi, :] = colsher_filter_2d(
                seg_phi, r_step, ring_pitch, beta, psi, window=window)

        if verbose:
            print(
                f'  segment Δz={d_signed:+d} '
                f'(β={np.degrees(beta):.1f}°): {num_seg} planes',
                flush=True)

    # Phase 2 — backproject each filtered plane into the z-slices it spans
    volume  = np.zeros((num_rings, image_size, image_size), dtype=np.float32)
    z_count = np.zeros(num_rings, dtype=np.float32)

    for iz in range(num_z):
        z1, z2 = ring_pairs[iz]
        z_lo   = min(z1, z2)
        z_hi   = max(z1, z2)

        bp = backproject_2d(arr[iz], phi_arr, r_arr, image_size, pixel_size)

        for z_v in range(z_lo, z_hi + 1):
            volume[z_v]  += bp
            z_count[z_v] += 1.0

    valid = z_count > 0
    volume[valid] /= z_count[valid, np.newaxis, np.newaxis]
    return volume


# ---------------------------------------------------------------------------
# SSRB utility (not used by fbp3d — kept for reference)
# ---------------------------------------------------------------------------


def ssrb_rebin(sino, scanner):
    """Single Slice Rebinning: map each plane to the nearest direct slice.

    This is a 2-D approximation and is NOT used by :func:`fbp3d`.  Kept as
    a utility for comparison or pre-processing.

    Parameters
    ----------
    sino : Sinogram3D (TOF=0 is used)
    scanner : Scanner

    Returns
    -------
    numpy.ndarray, shape [numRings, numPhi, numR], float32
    """
    num_rings = int(scanner.numRings)
    arr       = np.asarray(sino)[0]
    rebinned  = np.zeros(
        (num_rings, int(sino.numPhi), int(sino.numR)), dtype=np.float32)
    for iz in range(int(sino.numZ)):
        z1, z2  = sino.getRingPair(iz)
        z_mid   = min(int(round((z1 + z2) / 2.0)), num_rings - 1)
        rebinned[z_mid] += arr[iz]
    return rebinned


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser():
    p = argparse.ArgumentParser(
        description='3-D FBP reconstruction from a Sinogram3D (.sino) file.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('-s', '--scanner', required=True,
                   metavar='FILE', help='Scanner JSON file')
    p.add_argument('-i', '--input', required=True,
                   metavar='FILE', help='Input .sino file')
    p.add_argument('-o', '--output', required=True,
                   metavar='FILE',
                   help='Output image file (.nii, .nii.gz, .npy, or .rawd)')
    p.add_argument('--image_size', type=int, default=None, metavar='N',
                   help='Transaxial image size in pixels '
                        '(default: numR from sinogram)')
    p.add_argument('--fov', type=float, default=None, metavar='MM',
                   help='Transaxial FOV diameter in mm '
                        '(default: 2 * scanner_radius)')
    p.add_argument('--window', choices=list(_WINDOWS), default='hann',
                   help='Apodisation window for the Colsher filter')

    corr = p.add_argument_group('corrections (all optional)')
    corr.add_argument('--norm', metavar='FILE', default=None,
                      help='Sensitivity/normalisation histogram file')
    corr.add_argument('--norm_format', metavar='FMT', default=None,
                      help='Format of --norm file (e.g. H33, Interfile)')
    corr.add_argument('--randoms', metavar='FILE', default=None,
                      help='Randoms estimate histogram file')
    corr.add_argument('--randoms_format', metavar='FMT', default=None,
                      help='Format of --randoms file')
    corr.add_argument('--scatter', metavar='FILE', default=None,
                      help='Scatter estimate file')
    corr.add_argument('--scatter_format', metavar='FMT', default=None,
                      help='Format of --scatter file. Use "SCS" for '
                           'ScatterSpace (interpolated per LOR); any other '
                           'format is loaded via openProjectionData and '
                           'treated as a Histogram.')
    corr.add_argument('--mu', metavar='FILE', default=None,
                      help='Attenuation map (NIfTI .nii/.nii.gz)')
    corr.add_argument('--mu_scale', type=float, default=1.0, metavar='S',
                      help='Scale factor converting mu values to mm⁻¹ '
                           '(e.g. 0.1 for cm⁻¹ input) (default: %(default)s)')
    corr.add_argument('--use_gpu', action='store_true',
                      help='Use GPU Siddon for mu forward projection '
                           '(requires CUDA build)')

    p.add_argument('-v', '--verbose', action='store_true',
                   help='Print progress messages')
    return p


def main(argv=None):
    args = _build_parser().parse_args(argv)

    try:
        yrt = _get_yrt()
    except ImportError as exc:
        sys.exit(str(exc))

    scanner = yrt.Scanner(args.scanner)
    params  = yrt.SinogramParams.fromFile(scanner, args.input)
    sino    = yrt.Sinogram3DOwned(scanner, params)
    sino.readFromFile(args.input)

    # --- load optional corrections ---
    norm_histo    = None
    randoms_histo = None
    scatter_spc   = None
    mu_img        = None

    if args.norm is not None:
        if args.norm_format is None:
            sys.exit(
                '--norm_format is required when --norm is specified.')
        if args.norm_format.upper() == 'SINO':
            _p = yrt.SinogramParams.fromFile(scanner, args.norm)
            _s = yrt.Sinogram3DOwned(scanner, _p)
            _s.readFromFile(args.norm)
            norm_histo = _s
        else:
            norm_histo = yrt.openProjectionData(
                args.norm, args.norm_format, scanner, {})

    if args.randoms is not None:
        if args.randoms_format is None:
            sys.exit(
                '--randoms_format is required when --randoms is specified.')
        if args.randoms_format.upper() == 'SINO':
            _p = yrt.SinogramParams.fromFile(scanner, args.randoms)
            _s = yrt.Sinogram3DOwned(scanner, _p)
            _s.readFromFile(args.randoms)
            randoms_histo = _s
        else:
            randoms_histo = yrt.openProjectionData(
                args.randoms, args.randoms_format, scanner, {})

    if args.scatter is not None:
        if args.scatter_format is None:
            sys.exit(
                '--scatter_format is required when --scatter is specified.')
        if args.scatter_format.upper() == 'SCS':
            scatter_spc = yrt.ScatterSpace(scanner, args.scatter)
        else:
            scatter_spc = yrt.openProjectionData(
                args.scatter, args.scatter_format, scanner, {})

    if args.mu is not None:
        mu_img = yrt.ImageOwned(args.mu)

    volume = fbp3d(sino, scanner,
                   image_size=args.image_size,
                   fov=args.fov,
                   window=args.window,
                   norm=norm_histo,
                   randoms=randoms_histo,
                   scatter=scatter_spc,
                   mu_image=mu_img,
                   mu_scale=args.mu_scale,
                   use_gpu=args.use_gpu,
                   verbose=args.verbose)

    out = args.output
    if out.endswith('.nii') or out.endswith('.nii.gz'):
        import nibabel as nib
        num_rings  = volume.shape[0]
        image_size = volume.shape[1]
        fov        = args.fov or 2.0 * float(scanner.scannerRadius)
        pixel_size = fov / image_size
        dets_per_ring = int(scanner.detsPerRing)
        z_rings = np.array([scanner.getDetectorPos(r * dets_per_ring).z
                            for r in range(num_rings)], dtype=np.float64)
        ring_pitch = (float(z_rings[-1] - z_rings[0]) / (num_rings - 1)
                      if num_rings > 1 else float(scanner.axialFOV))
        # volume is [z, y, x] → NIfTI expects [x, y, z]
        vol_xyz = volume.transpose(2, 1, 0)
        affine = np.diag([pixel_size, pixel_size, ring_pitch,
                          1.0]).astype(np.float64)
        affine[:2, 3] = -(np.float64(image_size - 1)) / 2.0 * pixel_size
        affine[2, 3] = float(z_rings[0])
        nib.save(nib.Nifti1Image(vol_xyz, affine), out)
    elif out.endswith('.npy'):
        np.save(out, volume)
    else:
        import struct
        RAWD_MAGIC = 732174000
        with open(out, 'wb') as f:
            f.write(struct.pack('<ii', RAWD_MAGIC, volume.ndim))
            f.write(np.array(volume.shape, dtype=np.uint64).tobytes())
            f.write(volume.astype(np.float32).tobytes())

    if args.verbose:
        print(f'Wrote {out}  shape={volume.shape}')


if __name__ == '__main__':
    main()
