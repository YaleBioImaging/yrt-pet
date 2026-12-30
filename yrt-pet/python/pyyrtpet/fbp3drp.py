"""3D FBP with reprojection (3DRP, Kinahan and Rogers 1989) from a Sinogram3D.

Steps
-----
1. Resample the ring-pair sinogram (span 1) to oblique parallel projections
   p(tan_theta, phi, s, zm), where the LOR is
       x = -s sin(phi) + t cos(phi)
       y =  s cos(phi) + t sin(phi)
       z =  zm + t tan_theta
   Prompts minus randoms and sensitivity are summed separately in each cell,
   then divided.  The ring positions come from the scanner LUT, so axial gaps
   are handled, and tan_theta depends on s for a given ring pair.
2. First estimate: single slice rebinning of the small ring differences and
   2D FBP.
3. Cells without data (LORs leaving the axial FOV, detector gaps) are filled
   with forward projections of the first estimate.
4. 2D Colsher filter for each (tan_theta, phi).
5. 3D voxel-driven backprojection along the oblique LORs.

Requires numpy, scipy and numba (nibabel for NIfTI files).  prompts.sino has
to be made with the corrected Sinogram3D::getBinIdFromDetPair (phi is the
angle of the LOR and the sign of the segment follows phi).

Units: the image is in counts per mm of LOR and per unit of sensitivity.
"""

import argparse
import json
import os
import time

import numba as nb
import numpy as np
import scipy.fft as sfft

RAWD_MAGIC = 732174000


# ---------------------------------------------------------------------------
# Resampling to oblique parallel projections
# ---------------------------------------------------------------------------

@nb.njit(parallel=True, fastmath=True, cache=True)
def _splat(num, den, y, n, z1, z2, half_chord, s0, tan_lo, tan_hi, zm0, dz):
    """Add the planes y, n [plane, phi, s] to num, den [phi, s, zm].

    A sample goes to the cell if tan_lo <= tan_theta < tan_hi.
    """
    n_phi, n_s, n_zm = num.shape
    for i in nb.prange(n_phi):
        for p in range(y.shape[0]):
            dz12 = z1[p] - z2[p]
            u = (0.5 * (z1[p] + z2[p]) - zm0) / dz
            k = int(np.floor(u))
            if k < 0 or k + 1 >= n_zm:
                continue
            w = u - k
            for j in range(n_s):
                tan = dz12 / (2.0 * half_chord[j])
                if tan < tan_lo or tan >= tan_hi:
                    continue
                a = y[p, i, j + s0]
                b = n[p, i, j + s0]
                num[i, j, k] += (1.0 - w) * a
                num[i, j, k + 1] += w * a
                den[i, j, k] += (1.0 - w) * b
                den[i, j, k + 1] += w * b


# ---------------------------------------------------------------------------
# Projection and backprojection
# ---------------------------------------------------------------------------

@nb.njit(parallel=True, fastmath=True, cache=True)
def _forward(out, mask, img, vxy, vz, z0, tan, cphi, sphi, s_arr, zm0, dz,
             step):
    """Line integrals of img [y, x, z] where mask [phi, s, zm] is True."""
    n_phi, n_s, n_zm = out.shape
    ny, nx, nz = img.shape
    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    rmax = 0.5 * vxy * (nx - 1)
    scale = step * np.sqrt(1.0 + tan * tan)
    for i in nb.prange(n_phi):
        c = cphi[i]
        s_ = sphi[i]
        acc = np.zeros(n_zm, dtype=np.float32)
        for j in range(n_s):
            s = s_arr[j]
            if abs(s) >= rmax or not mask[i, j].any():
                continue
            acc[:] = 0.0
            tm = np.sqrt(rmax * rmax - s * s)
            nt = int(np.ceil(2.0 * tm / step))
            for it in range(nt):
                t = (it - 0.5 * (nt - 1)) * step
                fx = (-s * s_ + t * c) / vxy + cx
                fy = (s * c + t * s_) / vxy + cy
                ix = int(np.floor(fx))
                iy = int(np.floor(fy))
                if ix < 0 or iy < 0 or ix + 1 >= nx or iy + 1 >= ny:
                    continue
                wx = fx - ix
                wy = fy - iy
                c00 = img[iy, ix]
                c01 = img[iy, ix + 1]
                c10 = img[iy + 1, ix]
                c11 = img[iy + 1, ix + 1]
                w00 = (1 - wy) * (1 - wx)
                w01 = (1 - wy) * wx
                w10 = wy * (1 - wx)
                w11 = wy * wx
                off = (zm0 + t * tan - z0) / vz
                r = dz / vz
                for k in range(n_zm):
                    fz = off + k * r
                    iz = int(np.floor(fz))
                    if iz < 0 or iz + 1 >= nz:
                        continue
                    wz = fz - iz
                    v0 = (w00 * c00[iz] + w01 * c01[iz] + w10 * c10[iz]
                          + w11 * c11[iz])
                    v1 = (w00 * c00[iz + 1] + w01 * c01[iz + 1]
                          + w10 * c10[iz + 1] + w11 * c11[iz + 1])
                    acc[k] += (1 - wz) * v0 + wz * v1
            for k in range(n_zm):
                if mask[i, j, k]:
                    out[i, j, k] = acc[k] * scale


@nb.njit(parallel=True, fastmath=True, cache=True)
def _backproject(img, g, weight, vxy, z0, tan, cphi, sphi, s_min, ds, zm0,
                 dz):
    """Add weight * backprojection of g [phi, s, zm] to img [y, x, z].

    The slice spacing of the image is dz.
    """
    n_phi, n_s, n_zm = g.shape
    ny, nx, nz = img.shape
    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    r2max = (0.5 * vxy * nx) ** 2
    for iy in nb.prange(ny):
        y = (iy - cy) * vxy
        for ix in range(nx):
            x = (ix - cx) * vxy
            if x * x + y * y > r2max:
                continue
            line = img[iy, ix]
            for i in range(n_phi):
                fs = (-x * sphi[i] + y * cphi[i] - s_min) / ds
                j = int(np.floor(fs))
                if j < 0 or j + 1 >= n_s:
                    continue
                ws = fs - j
                t = x * cphi[i] + y * sphi[i]
                fz = (z0 - t * tan - zm0) / dz
                k0 = int(np.floor(fz))
                wz = fz - k0
                a00 = weight * (1 - ws) * (1 - wz)
                a01 = weight * (1 - ws) * wz
                a10 = weight * ws * (1 - wz)
                a11 = weight * ws * wz
                g0 = g[i, j]
                g1 = g[i, j + 1]
                lo = max(0, -k0)
                hi = min(nz, n_zm - 1 - k0)
                for k in range(lo, hi):
                    line[k] += (a00 * g0[k + k0] + a01 * g0[k + k0 + 1]
                                + a10 * g1[k + k0] + a11 * g1[k + k0 + 1])


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def _window(freq, nyquist, name, cutoff):
    u = np.abs(freq) / (cutoff * nyquist)
    if name == 'ram-lak':
        w = np.ones_like(u)
    elif name == 'hann':
        w = 0.5 + 0.5 * np.cos(np.pi * np.minimum(u, 1.0))
    elif name == 'hamming':
        w = 0.54 + 0.46 * np.cos(np.pi * np.minimum(u, 1.0))
    else:
        raise ValueError(f'unknown window {name}')
    return np.where(u <= 1.0 + 1e-9, w, 0.0)


def colsher_response(nu_s, nu_zm, tan_theta, tan_max):
    """Colsher filter on the frequencies of (s, zm).

    For theta in [-psi, psi] and phi in [0, pi).  With zm = v / cos(theta),
    the axial frequency of the image is nu_zm for every theta, so
    c = sqrt(1 - nu_z^2 / |nu|^2) is the sine of the polar angle, and
    H = |nu| / (2 arcsin(min(1, sin(psi) / c))).
    """
    cos_t = 1.0 / np.sqrt(1.0 + tan_theta ** 2)
    sin_psi = tan_max / np.sqrt(1.0 + tan_max ** 2)
    nu2 = nu_s ** 2 + (nu_zm / cos_t) ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        c = np.sqrt(np.maximum(1.0 - nu_zm ** 2 / nu2, 0.0))
        ratio = np.where(c > sin_psi, sin_psi / c, 1.0)
    ratio = np.where(nu2 > 0, ratio, 1.0)
    return np.sqrt(nu2) / (2.0 * np.arcsin(ratio))


def make_filter(n_s, n_zm, ds, dz, tan_theta, tan_max, window, cutoff,
                cutoff_z):
    """Frequency response of the filter for linear convolution.

    The response is computed on a grid 4 times finer and cut to the length
    of the data in (s, zm): the DC term is then the one of a finite kernel
    (setting it to 0 on the data grid gives a negative offset).
    """
    m_s = sfft.next_fast_len(2 * n_s, real=True)
    m_z = sfft.next_fast_len(2 * n_zm)
    m_s += m_s % 2
    m_z += m_z % 2
    f_s = 4 * m_s
    f_z = 4 * m_z
    nu_s = np.fft.rfftfreq(f_s, ds)[None, :]
    nu_z = np.fft.fftfreq(f_z, dz)[:, None]
    resp = colsher_response(nu_s, nu_z, tan_theta, tan_max)
    resp *= _window(nu_s, 0.5 / ds, window, cutoff)
    resp *= _window(nu_z, 0.5 / dz, window, cutoff_z)
    ker = sfft.irfft2(resp, s=(f_z, f_s), workers=-1)
    iz = np.fft.fftfreq(m_z, 1.0 / m_z).astype(int)
    js = np.fft.fftfreq(m_s, 1.0 / m_s).astype(int)
    ker = ker[np.ix_(iz, js)]
    return sfft.rfft2(ker).real.astype(np.float32), (m_z, m_s)


def filter_views(p, resp, shape, workers):
    """Filter p [phi, s, zm] in place, a few views at a time."""
    n_phi, n_s, n_zm = p.shape
    chunk = max(1, workers)
    for i in range(0, n_phi, chunk):
        v = p[i:i + chunk].transpose(0, 2, 1)
        f = sfft.rfft2(v, s=shape, workers=workers)
        f *= resp
        v = sfft.irfft2(f, s=shape, workers=workers)
        p[i:i + chunk] = v[:, :n_zm, :n_s].transpose(0, 2, 1)


def fill_gaps_2d(p, ok):
    """Fill the cells of p [phi, s, zm] without data (normalized smoothing)."""
    from scipy.ndimage import gaussian_filter
    if ok.all():
        return p
    w = ok.astype(np.float32)
    # phi wraps with a flip of s
    pad = 6
    q = np.where(ok, p, 0.0).astype(np.float32)
    q = np.concatenate([q[-pad:, ::-1], q, q[:pad, ::-1]])
    w = np.concatenate([w[-pad:, ::-1], w, w[:pad, ::-1]])
    a = gaussian_filter(q, (1.5, 1.5, 1.0), truncate=4)
    b = gaussian_filter(w, (1.5, 1.5, 1.0), truncate=4)
    f = np.where(b > 1e-3, a / np.maximum(b, 1e-3), 0.0)[pad:-pad]
    return np.where(ok, p, f)


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

class Geometry:
    """Sinogram geometry (span 1) and ring positions."""

    def __init__(self, num_phi, num_r, r_max, ring_z, ring_pairs, radius):
        self.num_phi = num_phi
        self.num_r = num_r
        self.ds = 2.0 * r_max / num_r
        self.s = -r_max + (np.arange(num_r) + 0.5) * self.ds
        self.phi = (np.arange(num_phi) + 0.5) * np.pi / num_phi
        self.ring_z = np.asarray(ring_z, dtype=np.float64)
        self.ring_pairs = np.asarray(ring_pairs)
        # Effective radius of the interactions, for tan_theta
        self.radius = radius


def lors_per_bin(det_xy, geo, min_ang_diff):
    """Number of LORs in each (phi, s) bin, the same for all ring pairs.

    det_xy: [layer, trans, 2] transaxial positions of the detectors of a ring.
    """
    cnt = np.zeros((geo.num_phi, geo.num_r), dtype=np.float32)
    _count_lors(cnt, det_xy.astype(np.float64), min_ang_diff, geo.s[0],
                geo.ds)
    return cnt


@nb.njit(cache=True)
def _count_lors(cnt, xy, min_ang_diff, s_first, ds):
    n_l, n_t, _ = xy.shape
    n_phi, n_s = cnt.shape
    for l1 in range(n_l):
        for l2 in range(n_l):
            for t1 in range(n_t):
                for t2 in range(t1):
                    d = t1 - t2
                    if min(d, n_t - d) < min_ang_diff:
                        continue
                    dx = xy[l1, t1, 0] - xy[l2, t2, 0]
                    dy = xy[l1, t1, 1] - xy[l2, t2, 1]
                    ln = np.sqrt(dx * dx + dy * dy)
                    if dy < 0 or (dy == 0 and dx < 0):
                        dx = -dx
                        dy = -dy
                    ux = dx / ln
                    uy = dy / ln
                    i = min(int(np.arctan2(uy, ux) / np.pi * n_phi),
                            n_phi - 1)
                    s = xy[l1, t1, 1] * ux - xy[l1, t1, 0] * uy
                    j = int(np.floor((s - s_first) / ds + 0.5))
                    if 0 <= j < n_s:
                        cnt[i, j] += 1.0


def reconstruct(prompts, geo, norm=None, lors=None, randoms=None,
                randoms_scale=1.0, mu=None, mu_vxy=None, mu_vz=None,
                mu_z0=None, tan_max=None, d_tan=None, max_ring_diff_init=None,
                vxy=1.0, fov=300.0, window='ram-lak', cutoff=1.0,
                cutoff_z=1.0, window_init='hann', den_thr=0.05,
                method='3drp', verbose=False, workers=1):
    """Return (image [z, y, x], z positions).

    prompts, norm, randoms: [plane, phi, s] arrays (memory maps are fine),
    where norm is the sum of the sensitivities of the LORs of each bin.
    Without norm, lors [phi, s] is the number of LORs of each bin.
    mu: attenuation image [y, x, z] in 1/mm on a centered grid.
    method: '3drp', or 'ssrb' (2D FBP of |tan_theta| <= tan_max).
    """
    nb.set_num_threads(min(workers, nb.config.NUMBA_NUM_THREADS))
    t_start = time.time()

    def log(msg):
        if verbose:
            print(f'[{time.time() - t_start:7.1f} s] {msg}', flush=True)

    z = geo.ring_z
    n_rings = len(z)
    pitch = (z[-1] - z[0]) / (n_rings - 1)
    dz = 0.5 * pitch
    z1 = z[geo.ring_pairs[:, 0]]
    z2 = z[geo.ring_pairs[:, 1]]
    half_l = 0.5 * (z[-1] - z[0])
    z_mid = 0.5 * (z[-1] + z[0])

    if tan_max is None:
        tan_max = 0.5
    tan_lim = (z[-1] - z[0]) / (2.0 * geo.radius)
    tan_max = min(tan_max, tan_lim)
    if d_tan is None:
        # shift of half a ring at 100 mm from the center
        d_tan = pitch / 100.0
    n_half = max(1, int(round(tan_max / d_tan - 0.5)))
    d_tan = tan_max / (n_half + 0.5)

    # Radial range
    s0 = max(0, int(np.floor((-0.5 * fov - geo.s[0]) / geo.ds)) - 2)
    s_arr = geo.s[s0:geo.num_r - s0]
    n_s = len(s_arr)
    half_chord = np.sqrt(np.maximum(geo.radius ** 2 - s_arr ** 2, 1.0))
    cphi = np.cos(geo.phi)
    sphi = np.sin(geo.phi)
    n_phi = geo.num_phi
    d_phi = np.pi / n_phi

    # Image grid
    n_xy = int(np.ceil(fov / vxy))
    n_z = 2 * n_rings - 1
    z0 = z[0]
    zi = z0 + dz * np.arange(n_z)

    def resample(tan_lo, tan_hi, zm0, n_zm):
        num = np.zeros((n_phi, n_s, n_zm), dtype=np.float32)
        den = np.zeros_like(num)
        # tan_theta spans [.., dz12 / (2 min(chord))] over s
        a = (z1 - z2) / (2.0 * half_chord.min())
        b = (z1 - z2) / (2.0 * half_chord.max())
        sel = np.nonzero((np.maximum(a, b) >= tan_lo)
                         & (np.minimum(a, b) < tan_hi))[0]
        for k in range(0, len(sel), 64):
            idx = sel[k:k + 64]
            y = np.array(prompts[idx], dtype=np.float32)
            if randoms is not None:
                y -= randoms_scale * np.asarray(randoms[idx],
                                                dtype=np.float32)
            if norm is not None:
                n = np.array(norm[idx], dtype=np.float32)
                y[n <= 0] = 0.0
            else:
                n = np.broadcast_to(lors, y.shape).astype(np.float32)
            _splat(num, den, y, n, z1[idx], z2[idx], half_chord, s0, tan_lo,
                   tan_hi, zm0, dz)
        pos = den[den > 0]
        ok = den > den_thr * (np.median(pos[::97]) if pos.size else 1.0)
        p = np.divide(num, den, out=np.zeros_like(num), where=ok)
        return p, ok

    def forward(img, i_vxy, i_vz, i_z0, tan, zm0, n_zm, mask):
        out = np.zeros((n_phi, n_s, n_zm), dtype=np.float32)
        _forward(out, mask, img, i_vxy, i_vz, i_z0, tan, cphi, sphi, s_arr,
                 zm0, dz, float(i_vxy))
        return out

    def correct_attenuation(p, ok, tan, zm0, n_zm):
        if mu is not None:
            p *= np.exp(forward(mu, mu_vxy, mu_vz, mu_z0, tan, zm0, n_zm,
                                ok))

    # ---- 2D FBP of rebinned data (first estimate or final result) ----
    if method == 'ssrb':
        tan_2d, v2d, win_2d = tan_max, vxy, window
    else:
        if max_ring_diff_init is None:
            max_ring_diff_init = max(2, int(round(0.15 * n_rings)))
        tan_2d = min(max_ring_diff_init * pitch / (2.0 * geo.radius),
                     tan_max)
        # The projections are filled in a range where the noise of the
        # estimate matters: use a coarser grid and a smooth window
        v2d, win_2d = max(vxy, geo.ds), window_init
    p, ok = resample(-tan_2d, tan_2d + 1e-9, z0, n_z)
    correct_attenuation(p, ok, 0.0, z0, n_z)
    p = fill_gaps_2d(p, ok)
    m_s = 2 * sfft.next_fast_len(n_s, real=True)
    nu = np.fft.rfftfreq(4 * m_s, geo.ds)
    ker = np.fft.irfft(nu * _window(nu, 0.5 / geo.ds, win_2d,
                                    cutoff if method == 'ssrb' else 1.0))
    ker = ker[np.fft.fftfreq(m_s, 1.0 / m_s).astype(int)]
    f = sfft.rfft(p, n=m_s, axis=1, workers=workers)
    f *= np.fft.rfft(ker).real.astype(np.float32)[None, :, None]
    p = sfft.irfft(f, n=m_s, axis=1, workers=workers)[:, :n_s]
    p = np.ascontiguousarray(p)
    del f
    n2d = int(np.ceil(fov / v2d))
    est = np.zeros((n2d, n2d, n_z), dtype=np.float32)
    _backproject(est, p, d_phi, v2d, z0, 0.0, cphi, sphi, s_arr[0], geo.ds,
                 z0, dz)
    log(f'SSRB + 2D FBP, |tan_theta| < {tan_2d:.3f}')
    if method == 'ssrb':
        return est.transpose(2, 0, 1), zi

    # ---- 3D FBP ----
    img = np.zeros((n_xy, n_xy, n_z), dtype=np.float32)
    for k in range(-n_half, n_half + 1):
        tan = k * d_tan
        # Every LOR crossing the image cylinder
        ext = half_l + abs(tan) * 0.5 * fov
        n_ext = int(np.ceil((ext - half_l) / dz)) + 1
        n_zm = n_z + 2 * n_ext
        zm0 = z0 - n_ext * dz
        p, ok = resample(tan - 0.5 * d_tan, tan + 0.5 * d_tan, zm0, n_zm)
        correct_attenuation(p, ok, tan, zm0, n_zm)
        miss = ~ok
        rep = forward(est, v2d, dz, z0, tan, zm0, n_zm, miss)
        p[miss] = rep[miss]
        resp, shape = make_filter(n_s, n_zm, geo.ds, dz, tan, tan_max,
                                  window, cutoff, cutoff_z)
        filter_views(p, resp, shape, workers)
        # d(theta) cos(theta) = d(tan) cos^3(theta)
        weight = d_phi * d_tan * (1.0 + tan * tan) ** -1.5
        _backproject(img, p, weight, vxy, z0, tan, cphi, sphi, s_arr[0],
                     geo.ds, zm0, dz)
        inside = np.abs(zm0 + dz * np.arange(n_zm) - z_mid) <= half_l
        log(f'tan_theta {tan:+.3f} ({k + n_half + 1}/{2 * n_half + 1}): '
            f'{100 * ok[:, :, inside].mean():.0f}% of the cells measured')
    return img.transpose(2, 0, 1), zi


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def open_sino(fname):
    """Memory map of a .sino file, [plane, phi, s]."""
    with open(fname, 'rb') as f:
        magic, ndim = np.fromfile(f, dtype=np.int32, count=2)
        if magic != RAWD_MAGIC or ndim != 4:
            raise ValueError(f'{fname} is not a 4D YRT-PET array')
        dims = np.fromfile(f, dtype=np.uint64, count=4).astype(int)
        offset = f.tell()
    return np.memmap(fname, dtype=np.float32, mode='r', offset=offset,
                     shape=tuple(dims))[0]


def ring_pairs(n_rings, max_ring_diff):
    """(ring 1, ring 2) of the planes: segments 0, +1, -1, +2, -2, ..."""
    out = [(r, r) for r in range(n_rings)]
    for d in range(1, max_ring_diff + 1):
        out += [(r, r + d) for r in range(n_rings - d)]
        out += [(r + d, r) for r in range(n_rings - d)]
    return np.array(out)


def read_scanner(fname):
    """Scanner JSON file and detector positions [layer, ring, trans, 3]."""
    with open(fname) as f:
        js = json.load(f)
    n_rings = int(js['num_rings'])
    n_trans = int(js['dets_per_ring'])
    n_doi = int(js['num_doi'])
    if js.get('detCoord'):
        lut = js['detCoord']
        if not os.path.isabs(lut):
            lut = os.path.join(os.path.dirname(os.path.abspath(fname)), lut)
        pos = np.fromfile(lut, dtype=np.float32).reshape(-1, 6)[:, :3]
        pos = pos.reshape(n_doi, n_rings, n_trans, 3)
    else:
        # Same positions as DetRegular::generateLUT
        n_det = int(js['dets_per_block'])
        a = np.repeat(np.arange(n_trans // n_det), n_det)
        a = a * 2 * np.pi * n_det / n_trans
        u = np.tile((np.arange(n_det) + 0.5) / n_det - 0.5, n_trans // n_det)
        u = u * js['crystalSize_trans'] * n_det if n_det > 1 else 0.0 * u
        r = js['scannerRadius'] + js['crystalDepth'] * (np.arange(n_doi) + 0.5)
        r = r[:, None, None]
        z = ((np.arange(n_rings) + 0.5) / n_rings - 0.5) * js['axialFOV']
        pos = np.empty((n_doi, n_rings, n_trans, 3), dtype=np.float32)
        pos[..., 0] = r * np.cos(a) - u * np.sin(a)
        pos[..., 1] = r * np.sin(a) + u * np.cos(a)
        pos[..., 2] = z[None, :, None]
    return js, pos


def main():
    ap = argparse.ArgumentParser(
        description='3D FBP with reprojection from a span 1 .sino file',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--scanner', required=True)
    ap.add_argument('--input', required=True, help='prompts (.sino, span 1)')
    ap.add_argument('--out', required=True, help='image (.nii or .nii.gz)')
    ap.add_argument('--norm', help='sum of the sensitivities (.sino)')
    ap.add_argument('--randoms', help='randoms (.sino)')
    ap.add_argument('--randoms_scale', type=float,
                    help='factor to counts: the scan duration in s if the '
                         'randoms come from RandomsHistogram')
    ap.add_argument('--mu', help='attenuation image (NIfTI)')
    ap.add_argument('--mu_scale', type=float, default=0.1,
                    help='factor from the units of --mu to 1/mm')
    ap.add_argument('--method', choices=['3drp', 'ssrb'], default='3drp')
    ap.add_argument('--tan_max', type=float, default=0.5,
                    help='largest tangent of the axial angle')
    ap.add_argument('--d_tan', type=float,
                    help='step in tan_theta (default: ring pitch / 100 mm)')
    ap.add_argument('--max_ring_diff_init', type=int,
                    help='ring differences used for the first estimate '
                         '(default: 15%% of the number of rings)')
    ap.add_argument('--vxy', type=float, default=1.0, help='pixel size (mm)')
    ap.add_argument('--fov', type=float, default=300.0,
                    help='transaxial field of view (mm), has to contain all '
                         'the activity')
    ap.add_argument('--window', default='hann',
                    choices=['ram-lak', 'hann', 'hamming'])
    ap.add_argument('--cutoff', type=float, default=1.0,
                    help='radial cutoff (fraction of Nyquist)')
    ap.add_argument('--cutoff_z', type=float, default=1.0,
                    help='axial cutoff (fraction of Nyquist, half a ring)')
    ap.add_argument('--num_threads', type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.randoms and a.randoms_scale is None:
        ap.error('--randoms needs --randoms_scale (scan duration in s for '
                 'rates from RandomsHistogram, 1 for counts)')

    import nibabel as nib

    js, pos = read_scanner(a.scanner)
    with open(os.path.splitext(a.input)[0] + '.sinoparams') as f:
        sp = json.load(f)
    if sp['span'] != 1 or sp['numTOF'] != 1:
        ap.error('needs a non-TOF sinogram with span 1')
    radius = float(np.hypot(pos[..., 0], pos[..., 1]).mean())
    ring_z = pos[..., 2].mean(axis=(0, 2))
    geo = Geometry(sp['numPhi'], sp['numR'], float(js['scannerRadius']),
                   ring_z, ring_pairs(len(ring_z), sp['maxRingDiff']), radius)

    prompts = open_sino(a.input)
    norm = open_sino(a.norm) if a.norm else None
    randoms = open_sino(a.randoms) if a.randoms else None
    lors = None
    if norm is None:
        lors = lors_per_bin(pos[:, 0, :, :2], geo, int(js['min_ang_diff']))

    kw = {}
    if a.mu:
        m = nib.load(a.mu)
        arr = np.asarray(m.dataobj, dtype=np.float32)
        vx, vy, vz = (float(v) for v in m.header.get_zooms()[:3])
        if abs(vx - vy) > 1e-3 or arr.shape[0] != arr.shape[1]:
            ap.error('--mu needs square pixels and a square matrix')
        # YRT-PET files: x and y offsets are flipped in the NIfTI affine
        off = [-m.affine[0, 3], -m.affine[1, 3]]
        if max(abs(o + 0.5 * (arr.shape[0] - 1) * vx) for o in off) > vx:
            ap.error('--mu has to be centered in x and y')
        step = max(1, int(1.5 / vx))
        step_z = max(1, int(1.5 / vz))
        n = arr.shape[0] // step * step
        nz = arr.shape[2] // step_z * step_z
        lo = (arr.shape[0] - n) // 2
        arr = arr[lo:lo + n, lo:lo + n, :nz]
        arr = arr.reshape(n // step, step, n // step, step, nz // step_z,
                          step_z).mean(axis=(1, 3, 5))
        kw = dict(mu=np.ascontiguousarray(arr.transpose(1, 0, 2))
                  * np.float32(a.mu_scale),
                  mu_vxy=vx * step, mu_vz=vz * step_z,
                  mu_z0=float(m.affine[2, 3]) + 0.5 * (step_z - 1) * vz)
        m_mm = kw['mu']
        m_med = float(np.median(m_mm[m_mm > 0.3 * np.percentile(m_mm, 99.9)]))
        print(f'mu map: median in the object {m_med:.4f} 1/mm (water: 0.0096)')
        if not 0.004 < m_med < 0.025:
            ap.error('the mu map is not in 1/mm after --mu_scale')

    img, z = reconstruct(
        prompts, geo, norm=norm, lors=lors, randoms=randoms,
        randoms_scale=a.randoms_scale or 1.0, tan_max=a.tan_max,
        d_tan=a.d_tan, max_ring_diff_init=a.max_ring_diff_init, vxy=a.vxy,
        fov=a.fov, window=a.window, cutoff=a.cutoff, cutoff_z=a.cutoff_z,
        method=a.method, verbose=True, workers=a.num_threads, **kw)

    # Same NIfTI convention as YRT-PET (x and y flipped in the affine)
    n = img.shape[1]
    off = 0.5 * (n - 1) * a.vxy
    affine = np.diag([-a.vxy, -a.vxy, z[1] - z[0], 1.0])
    affine[:3, 3] = [off, off, z[0]]
    nib.save(nib.Nifti1Image(img.transpose(2, 1, 0), affine), a.out)
    print('Wrote', a.out, img.shape)


if __name__ == '__main__':
    main()
