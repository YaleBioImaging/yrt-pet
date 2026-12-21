#!/usr/bin/env python
"""Distribute a non-TOF scatter estimate over the TOF dimension of the
scatter space.

Two steps, as two sub-commands:

shape
    Bin the prompts of a list-mode (with TOF) into a scatter space with
    ``--n_tof`` TOF bins, subtract the randoms (spread evenly over the TOF
    range of the data), pool neighbouring bins and normalize, for each LOR of
    the scatter space, its TOF profile. The output is a scatter-space file
    holding the TOF profile (no units).

    The profile of an LOR covers both detector orders: with the TOF swap of
    ScatterSpace, (p1, a1, p2, a2, t) holds the positive TOF values of the
    LOR and (p2, a2, p1, a1, t) its negative TOF values. For every bin b,
    ``sum_t profile[b, t] + sum_t profile[swap(b), t] = 1``.

apply
    Multiply a non-TOF scatter estimate (``scatter.scs`` of
    yrtpet_estimate_scatter, one TOF bin) by a TOF profile and divide by the
    TOF bin width in mm. The output is a TOF scatter estimate, in the same
    units as the input per mm of TOF position, which is what the TOF projector
    expects (TimeOfFlightHelper uses a Gaussian density in 1/mm). Integrated
    over the TOF position of an event, it gives back the non-TOF estimate.

Typical use: one ``shape`` from the full scan (or from a long time window), one
``apply`` per frame:

    python distribute_scatter_tof.py shape --scanner NX.json \\
        --prompts lm.lm --prompts_format NXLISTMODE \\
        --plugin_option lut_dir=/path/to/lut --plugin_option time_window=2.2e-9 \\
        --randoms frame_*/scatter/intermediary_randoms.scs \\
        --n_tof 14 --out tof_shape.scs

    python distribute_scatter_tof.py apply --scanner NX.json \\
        --scatter frame_0014/scatter/scatter.scs --shape tof_shape.scs \\
        --out frame_0014/scatter/scatter_tof.scs

The randoms given to ``shape`` must be non-TOF scatter-space files in counts
covering the same time window as the list-mode (for example the
``intermediary_randoms.scs`` of every frame, which are summed).
"""

import argparse
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d

import pyyrtpet as yrt

SPEED_OF_LIGHT_MM_PS = 0.299792458
TWOPI = np.float32(2.0 * np.pi)


# %% Scatter-space geometry


class ScatterSpaceGeometry:
    """Index computations of yrt::ScatterSpace, vectorized with numpy.

    Mirrors ScatterSpace::histogramBinToScatterSpacePosition followed by
    ScatterSpace::getNearestNeighborIndex, including the TOF swap for
    negative TOF values. Computations are done in float32 like the C++ code.
    """

    def __init__(self, axial_fov, radius, n_tof, n_planes, n_angles):
        self.axial_fov = np.float32(axial_fov)
        self.radius = np.float32(radius)
        self.n_tof = int(n_tof)
        self.n_planes = int(n_planes)
        self.n_angles = int(n_angles)
        self.max_tof_ps = np.float32(2.0 * self.radius / SPEED_OF_LIGHT_MM_PS)
        self.tof_step_ps = np.float32(self.max_tof_ps / self.n_tof)
        self.plane_step = np.float32(self.axial_fov / self.n_planes)
        self.angle_step = np.float32(TWOPI / self.n_angles)

    @classmethod
    def from_scanner(cls, scanner, n_tof, n_planes, n_angles):
        return cls(scanner.axialFOV, scanner.scannerRadius, n_tof, n_planes,
                   n_angles)

    @property
    def shape(self):
        return (self.n_tof, self.n_planes, self.n_angles, self.n_planes,
                self.n_angles)

    @property
    def size(self):
        return int(np.prod(self.shape))

    @property
    def tof_step_mm(self):
        """TOF bin width as a position along the LOR (mm)"""
        return float(self.tof_step_ps) * SPEED_OF_LIGHT_MM_PS / 2.0

    @property
    def tof_centers_ps(self):
        return self.tof_step_ps * (np.arange(self.n_tof) + 0.5)

    def plane_index(self, z):
        z = np.asarray(z, dtype=np.float32)
        half = self.axial_fov / np.float32(2)
        half_step = self.plane_step / np.float32(2)
        zc = np.clip(z, -half + half_step, half - half_step)
        idx = np.floor((zc + half) / self.plane_step).astype(np.int64)
        return np.clip(idx, 0, self.n_planes - 1)

    def angle_index(self, x, y):
        a = np.arctan2(np.asarray(y, dtype=np.float32),
                       np.asarray(x, dtype=np.float32))
        a = np.fmod(a, TWOPI)
        a = np.where(a < 0, a + TWOPI, a).astype(np.float32)
        idx = np.floor(a / self.angle_step).astype(np.int64)
        return np.clip(idx, 0, self.n_angles - 1)

    def tof_index(self, tof_ps):
        t = np.asarray(tof_ps, dtype=np.float32)
        half_step = self.tof_step_ps / np.float32(2)
        tc = np.clip(t, half_step, self.max_tof_ps - half_step)
        idx = np.floor(tc / self.tof_step_ps).astype(np.int64)
        return np.clip(idx, 0, self.n_tof - 1)

    def flat_index(self, pos1, pos2, tof_ps):
        """Flat scatter-space index of events.

        Parameters
        ----------
        pos1, pos2 : ndarray, shape (N, 3)
            Detector positions (x, y, z) in mm.
        tof_ps : ndarray, shape (N,)
            Signed TOF values in ps.

        Returns
        -------
        flat : ndarray of int64
        in_range : ndarray of bool
            False for events with |TOF| beyond the scatter-space TOF axis.
        """
        tof_ps = np.asarray(tof_ps, dtype=np.float32)
        neg = tof_ps < 0
        p1 = np.where(neg[:, None], pos2, pos1)
        p2 = np.where(neg[:, None], pos1, pos2)
        t_abs = np.abs(tof_ps)
        in_range = t_abs <= self.max_tof_ps

        it = self.tof_index(t_abs) if self.n_tof > 1 else \
            np.zeros(t_abs.shape, dtype=np.int64)
        iz1 = self.plane_index(p1[:, 2])
        ia1 = self.angle_index(p1[:, 0], p1[:, 1])
        iz2 = self.plane_index(p2[:, 2])
        ia2 = self.angle_index(p2[:, 0], p2[:, 1])

        nP, nA = self.n_planes, self.n_angles
        flat = (((it * nP + iz1) * nA + ia1) * nP + iz2) * nA + ia2
        return flat, in_range


def swap_detectors(x):
    """Swap (p1, a1) and (p2, a2), the two last pairs of axes."""
    nd = x.ndim
    axes = list(range(nd - 4)) + [nd - 2, nd - 1, nd - 4, nd - 3]
    return np.transpose(x, axes)


# %% Scanner and list-mode access


def get_detector_positions(scanner):
    num_dets = scanner.getNumDets()
    pos = np.empty((num_dets, 3), dtype=np.float32)
    for d in range(num_dets):
        p = scanner.getDetectorPos(d)
        pos[d] = (p.x, p.y, p.z)
    return pos


def get_allowed_detectors(scanner):
    if not scanner.hasMask():
        return None
    num_dets = scanner.getNumDets()
    return np.array([scanner.isDetectorAllowed(d) for d in range(num_dets)],
                    dtype=bool)


def iter_listmode_chunks(lm, chunk_size=20_000_000):
    """Yield (d1, d2, tof_ps) arrays from a list-mode, by chunks."""
    if not lm.hasTOF():
        raise ValueError('The list-mode has no TOF information')
    n = lm.count()
    try:
        d1a = lm.getDetector1Array()
        d2a = lm.getDetector2Array()
        ta = lm.getTOFArray()
    except AttributeError:
        d1a = None
    if d1a is not None:
        for s in range(0, n, chunk_size):
            e = min(n, s + chunk_size)
            yield d1a[s:e], d2a[s:e], ta[s:e]
        return
    print('Warning: list-mode does not expose its arrays, reading events '
          'one by one (slow)', file=sys.stderr)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        idx = range(s, e)
        d1 = np.fromiter((lm.getDetector1(i) for i in idx), np.int64, e - s)
        d2 = np.fromiter((lm.getDetector2(i) for i in idx), np.int64, e - s)
        t = np.fromiter((lm.getTOFValue(i) for i in idx), np.float32, e - s)
        yield d1, d2, t


def histogram_prompts_tof(geom, det_pos, chunks, allowed=None):
    """Bin events into a TOF scatter space.

    Returns
    -------
    counts : ndarray, shape geom.shape, float32
    stats : dict
    """
    counts = np.zeros(geom.size, dtype=np.int64)
    stats = {'events': 0, 'masked': 0, 'beyond_tof_axis': 0,
             'max_abs_tof_ps': 0.0}
    for d1, d2, tof in chunks:
        d1 = np.asarray(d1, dtype=np.int64)
        d2 = np.asarray(d2, dtype=np.int64)
        tof = np.asarray(tof, dtype=np.float32)
        stats['events'] += d1.size
        if tof.size:
            stats['max_abs_tof_ps'] = max(stats['max_abs_tof_ps'],
                                          float(np.abs(tof).max()))
        keep = np.ones(d1.size, dtype=bool)
        if allowed is not None:
            keep = allowed[d1] & allowed[d2]
            stats['masked'] += int((~keep).sum())
        flat, in_range = geom.flat_index(det_pos[d1], det_pos[d2], tof)
        stats['beyond_tof_axis'] += int((keep & ~in_range).sum())
        keep &= in_range
        counts += np.bincount(flat[keep], minlength=geom.size)
    return counts.reshape(geom.shape).astype(np.float32), stats


# %% TOF profile


def randoms_fraction_per_tof_bin(geom, tof_window_ps):
    """Fraction of the randoms of an LOR in each TOF bin of one detector order.

    Randoms are spread evenly over signed TOF values in
    [-tof_window_ps / 2, tof_window_ps / 2].
    """
    c = geom.tof_centers_ps.astype(np.float64)
    s = float(geom.tof_step_ps)
    half_w = tof_window_ps / 2.0
    overlap = np.clip(np.minimum(c + s / 2, half_w) - (c - s / 2), 0.0, s)
    return overlap / tof_window_ps


def rotation_pool(x):
    """Sum over all rotations of the scanner (angle 1 shifted along with
    angle 2), for every plane pair and angle difference.

    x has shape (..., n_planes, n_angles, n_planes, n_angles). The output
    has the same shape; bins with the same plane pair and the same angle
    difference hold the same value.
    """
    n_angles = x.shape[-1]
    lead = x.shape[:-4]
    n_planes = x.shape[-4]
    pooled = np.zeros(lead + (n_planes, n_planes, n_angles), dtype=np.float64)
    for a1 in range(n_angles):
        pooled += np.roll(x[..., :, a1, :, :], -a1, axis=-1)
    out = np.empty(x.shape, dtype=np.float32)
    for a1 in range(n_angles):
        out[..., :, a1, :, :] = np.roll(pooled, a1, axis=-1)
    return out


def smooth_angles(x, half_width):
    """Moving sum over +-half_width bins along both angle axes (wrapped)."""
    if half_width <= 0:
        return x.astype(np.float32, copy=True)
    width = 2 * half_width + 1
    y = uniform_filter1d(x, width, axis=-3, mode='wrap')
    y = uniform_filter1d(y, width, axis=-1, mode='wrap')
    return (y * width * width).astype(np.float32)


def _normalize_profile(net):
    """Normalize over TOF bins and both detector orders."""
    half = net.sum(axis=0)
    denom = half + swap_detectors(half)
    with np.errstate(invalid='ignore', divide='ignore'):
        prof = net / denom[None]
    return prof, denom


def compute_tof_profile(prompts_tof, randoms, geom, tof_window_ps,
                        smooth_half_width=1, min_counts=50.0):
    """TOF profile of every scatter-space bin.

    Parameters
    ----------
    prompts_tof : ndarray, shape geom.shape
        Prompts counts binned with TOF.
    randoms : ndarray, shape geom.shape[1:], or None
        Randoms counts of every LOR (both detector orders together, as in
        the intermediary_randoms.scs of yrtpet_estimate_scatter).
    tof_window_ps : float
        Full width of the signed TOF range of the randoms (ps).
    smooth_half_width : int
        Pooling over +-this many angle bins (both angles).
    min_counts : float
        Bins whose pooled prompts (both detector orders, all TOF bins) are
        below this value take the profile pooled over all rotations.

    Returns
    -------
    profile : ndarray, shape geom.shape, float32
    stats : dict
    """
    net = prompts_tof.astype(np.float32, copy=True)
    if randoms is not None:
        frac = randoms_fraction_per_tof_bin(geom, tof_window_ps)
        net -= (randoms[None].astype(np.float32) *
                frac[:, None, None, None, None].astype(np.float32))

    # Local pooling
    net_s = np.clip(smooth_angles(net, smooth_half_width), 0, None)
    counts_s = smooth_angles(prompts_tof, smooth_half_width).sum(axis=0)
    counts_s = counts_s + swap_detectors(counts_s)
    prof, denom = _normalize_profile(net_s)
    del net_s

    # Fallback: pooled over all rotations
    use_fallback = (counts_s < min_counts) | ~(denom > 0)
    if np.any(use_fallback):
        net_r = np.clip(rotation_pool(net), 0, None)
        prof_r, denom_r = _normalize_profile(net_r)
        del net_r
        prof = np.where(use_fallback[None], prof_r, prof)
        still_empty = use_fallback & ~(denom_r > 0)
    else:
        still_empty = np.zeros(use_fallback.shape, dtype=bool)

    # Last resort: flat over the TOF axis
    if np.any(still_empty):
        prof = np.where(still_empty[None],
                        np.float32(1.0 / (2 * geom.n_tof)), prof)

    stats = {'fraction_fallback': float(use_fallback.mean()),
             'fraction_flat': float(still_empty.mean())}
    return prof.astype(np.float32), stats


def apply_tof_profile(scatter_nontof, profile, geom):
    """TOF scatter estimate, per mm of TOF position.

    scatter_nontof has shape geom.shape[1:] (one TOF bin). The value of an LOR
    is taken as the average of its two detector orders.
    """
    s = scatter_nontof.astype(np.float32)
    s = np.float32(0.5) * (s + swap_detectors(s))
    return (s[None] * profile / np.float32(geom.tof_step_mm)).astype(
        np.float32)


# %% Scatter-space file I/O


def load_scs(scanner, fname):
    scs = yrt.ScatterSpace(scanner, fname)
    return np.array(scs, copy=True)


def save_scs(scanner, data, fname):
    n_tof, n_planes, n_angles = data.shape[0], data.shape[1], data.shape[2]
    scs = yrt.ScatterSpace(scanner, n_tof, n_planes, n_angles)
    scs.allocate()
    arr = np.array(scs, copy=False)
    arr[...] = data
    scs.writeToFile(fname)


def _guess_value(value):
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def _cast_value(key, value, type_name):
    if type_name == 'int':
        return int(value)
    if type_name == 'float':
        return float(value)
    if type_name == 'bool':
        if value.lower() in ('1', 'true', 'yes', 'on'):
            return True
        if value.lower() in ('0', 'false', 'no', 'off'):
            return False
        raise ValueError(f'Plugin option "{key}" expects a boolean, got '
                         f'"{value}"')
    if type_name == 'vector_of_strings':
        return value.split(',')
    if type_name == 'string':
        return value
    return _guess_value(value)


def parse_plugin_options(options, registered=None):
    """Turn ['key=value', ...] into the dict that openProjectionData expects.

    Parameters
    ----------
    options : list of str
        Options given on the command line, as key=value.
    registered : list of (format, name, type), optional
        Options of all the plugins, from yrt.getPluginOptions(). As in the
        yrt-pet executables, every registered option is passed, as None
        (empty) when it is not given, since plugins read their options
        without checking that they are present. Given values are converted
        to the registered type.
    """
    types = {name: type_name for _, name, type_name in registered or []}
    out = {name: None for name in types}
    for opt in options or []:
        if '=' not in opt:
            raise ValueError(f'Plugin option "{opt}" is not of the form '
                             'key=value')
        key, value = opt.split('=', 1)
        if types and key not in types:
            raise ValueError(f'Unknown plugin option "{key}". Known options: '
                             + ', '.join(sorted(types)))
        out[key] = _cast_value(key, value, types.get(key))
    return out


def get_registered_plugin_options():
    if hasattr(yrt, 'getPluginOptions'):
        return yrt.getPluginOptions()
    print('Warning: this build of pyyrtpet has no getPluginOptions, only the '
          'given plugin options are passed', file=sys.stderr)
    return None


# %% Command line


def run_shape(args):
    scanner = yrt.Scanner(args.scanner)

    randoms = None
    if args.randoms:
        randoms = None
        for fname in args.randoms:
            r = load_scs(scanner, fname)
            if r.shape[0] != 1:
                raise ValueError(f'{fname}: randoms must have one TOF bin')
            randoms = r[0] if randoms is None else randoms + r[0]
        n_planes, n_angles = randoms.shape[0], randoms.shape[1]
    else:
        if args.n_planes is None or args.n_angles is None:
            raise ValueError('--n_planes and --n_angles are needed without '
                             '--randoms')
        n_planes, n_angles = args.n_planes, args.n_angles
    if args.n_planes is not None and args.n_planes != n_planes:
        raise ValueError('--n_planes does not match the randoms file')
    if args.n_angles is not None and args.n_angles != n_angles:
        raise ValueError('--n_angles does not match the randoms file')

    geom = ScatterSpaceGeometry.from_scanner(scanner, args.n_tof, n_planes,
                                             n_angles)
    print(f'TOF axis: 0 to {geom.max_tof_ps:.1f} ps, {geom.n_tof} bins of '
          f'{geom.tof_step_ps:.1f} ps ({geom.tof_step_mm:.2f} mm)')

    options = parse_plugin_options(args.plugin_option,
                                   get_registered_plugin_options())
    lm = yrt.openProjectionData(args.prompts, args.prompts_format, scanner,
                                options)
    det_pos = get_detector_positions(scanner)
    allowed = get_allowed_detectors(scanner)
    prompts_tof, hstats = histogram_prompts_tof(
        geom, det_pos, iter_listmode_chunks(lm, args.chunk_size), allowed)
    print('Events read: {events}, masked: {masked}, beyond the TOF axis: '
          '{beyond_tof_axis}, max |TOF|: {max_abs_tof_ps:.1f} ps'.format(
              **hstats))

    tof_window_ps = args.tof_window_ps
    if tof_window_ps is None:
        tof_window_ps = 2.0 * hstats['max_abs_tof_ps']
    if not tof_window_ps > 0:
        # No events (empty frame): any window works, the profiles are flat
        tof_window_ps = 2.0 * float(geom.max_tof_ps)
        print('Warning: no events with TOF, flat TOF profiles',
              file=sys.stderr)
    print(f'Randoms spread over a TOF window of {tof_window_ps:.1f} ps')

    if args.save_prompts:
        save_scs(scanner, prompts_tof, args.save_prompts)

    profile, pstats = compute_tof_profile(
        prompts_tof, randoms, geom, tof_window_ps,
        smooth_half_width=args.smooth_angles, min_counts=args.min_counts)
    print('Bins using the rotation-pooled profile: '
          f'{100 * pstats["fraction_fallback"]:.2f}%, flat profile: '
          f'{100 * pstats["fraction_flat"]:.2f}%')
    save_scs(scanner, profile, args.out)


def run_apply(args):
    scanner = yrt.Scanner(args.scanner)
    scatter = load_scs(scanner, args.scatter)
    profile = load_scs(scanner, args.shape)
    if scatter.shape[0] != 1:
        raise ValueError('The scatter estimate must have one TOF bin')
    if scatter.shape[1:] != profile.shape[1:]:
        raise ValueError(f'Scatter {scatter.shape} and shape '
                         f'{profile.shape} have different sizes')
    geom = ScatterSpaceGeometry.from_scanner(
        scanner, profile.shape[0], profile.shape[1], profile.shape[2])
    out = apply_tof_profile(scatter[0], profile, geom)
    save_scs(scanner, out, args.out)


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('shape', help='TOF profile from a list-mode')
    p.add_argument('--scanner', required=True)
    p.add_argument('--prompts', required=True, help='List-mode file')
    p.add_argument('--prompts_format', required=True)
    p.add_argument('--plugin_option', action='append', default=[],
                   help='Option of the list-mode plugin, key=value '
                        '(repeat as needed), as for the yrt-pet executables')
    p.add_argument('--randoms', nargs='+', default=None,
                   help='Non-TOF randoms scatter-space files in counts, '
                        'summed, covering the time window of the list-mode')
    p.add_argument('--n_tof', type=int, required=True)
    p.add_argument('--n_planes', type=int, default=None)
    p.add_argument('--n_angles', type=int, default=None)
    p.add_argument('--tof_window_ps', type=float, default=None,
                   help='Full width of the signed TOF range of the randoms '
                        '(default: twice the largest |TOF| in the data)')
    p.add_argument('--smooth_angles', type=int, default=1,
                   help='Pool +-this many angle bins (default: 1)')
    p.add_argument('--min_counts', type=float, default=50.0,
                   help='Below this many pooled prompts, use the profile '
                        'pooled over all rotations (default: 50)')
    p.add_argument('--chunk_size', type=int, default=20_000_000)
    p.add_argument('--save_prompts', default=None,
                   help='Also save the TOF-binned prompts')
    p.add_argument('--out', required=True)
    p.set_defaults(func=run_shape)

    a = sub.add_parser('apply', help='TOF scatter from a TOF profile')
    a.add_argument('--scanner', required=True)
    a.add_argument('--scatter', required=True,
                   help='Scaled non-TOF scatter estimate (scatter.scs)')
    a.add_argument('--shape', required=True,
                   help='TOF profile from the "shape" command')
    a.add_argument('--out', required=True)
    a.set_defaults(func=run_apply)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
