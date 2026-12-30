"""Randoms sinogram (.sino, span 1, in counts) from singles rates.

r = 2 tau S1 S2 T, summed over the LORs of each bin.  The singles come from
the text file written by RandomsHistogram::writeToFile (time window in s,
then one rate in counts/s per detector).

yrt.convertToHistogram3D(RandomsHistogram) cannot be used for this:
RandomsHistogram::count() is 0, so the histogram is all zeros.
"""

import argparse
import json
import os

import numba as nb
import numpy as np

from fbp3drp import RAWD_MAGIC, read_scanner, ring_pairs


@nb.njit(cache=True)
def _pairs(xy, min_ang_diff, n_phi, n_s, r_max):
    """Transaxial detector pairs: end along +phi, other end, bin."""
    n_l, n_t, _ = xy.shape
    size = n_l * n_l * n_t * (n_t - 1) // 2
    da = np.empty(size, np.int32)
    db = np.empty(size, np.int32)
    ib = np.empty(size, np.int32)
    k = 0
    ds = 2.0 * r_max / n_s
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
                    a = l1 * n_t + t1
                    b = l2 * n_t + t2
                    if dy < 0 or (dy == 0 and dx < 0):
                        dx, dy, a, b = -dx, -dy, b, a
                    ux = dx / ln
                    uy = dy / ln
                    i = min(int(np.arctan2(uy, ux) / np.pi * n_phi),
                            n_phi - 1)
                    s = xy[l1, t1, 1] * ux - xy[l1, t1, 0] * uy
                    j = min(max(int((s + r_max) / ds), 0), n_s - 1)
                    da[k] = a
                    db[k] = b
                    ib[k] = i * n_s + j
                    k += 1
    return da[:k], db[:k], ib[:k]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _planes(out, s1, s2, da, db, ib, scale):
    for p in nb.prange(out.shape[0]):
        acc = np.zeros(out.shape[1], dtype=np.float64)
        for k in range(len(da)):
            acc[ib[k]] += s1[p, da[k]] * s2[p, db[k]]
        for j in range(out.shape[1]):
            out[p, j] = acc[j] * scale


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--scanner', required=True)
    ap.add_argument('--singles', required=True,
                    help='file from RandomsHistogram.writeToFile')
    ap.add_argument('--sinoparams', required=True,
                    help='.sinoparams file of the prompts')
    ap.add_argument('--scan_duration', type=float, required=True,
                    help='in seconds')
    ap.add_argument('--out', required=True, help='randoms (.sino)')
    ap.add_argument('--num_threads', type=int, default=os.cpu_count())
    a = ap.parse_args()
    nb.set_num_threads(min(a.num_threads, nb.config.NUMBA_NUM_THREADS))

    js, pos = read_scanner(a.scanner)
    n_doi, n_rings, n_trans, _ = pos.shape
    with open(a.sinoparams) as f:
        sp = json.load(f)
    if sp['span'] != 1 or sp['numTOF'] != 1:
        ap.error('needs a non-TOF sinogram with span 1')
    v = np.loadtxt(a.singles)
    tau, singles = v[0], v[1:]
    # [ring, layer * trans]
    singles = singles.reshape(n_doi, n_rings, n_trans).transpose(1, 0, 2)
    singles = np.ascontiguousarray(singles.reshape(n_rings, -1))

    da, db, ib = _pairs(pos[:, 0, :, :2].astype(np.float64),
                        int(js['min_ang_diff']), sp['numPhi'], sp['numR'],
                        float(js['scannerRadius']))
    rp = ring_pairs(n_rings, sp['maxRingDiff'])
    scale = 2.0 * tau * a.scan_duration
    total = 0.0
    with open(a.out, 'wb') as f:
        np.array([RAWD_MAGIC, 4], dtype=np.int32).tofile(f)
        np.array([1, len(rp), sp['numPhi'], sp['numR']],
                 dtype=np.uint64).tofile(f)
        for k in range(0, len(rp), 256):
            idx = rp[k:k + 256]
            out = np.empty((len(idx), sp['numPhi'] * sp['numR']),
                           dtype=np.float32)
            _planes(out, singles[idx[:, 0]], singles[idx[:, 1]], da, db, ib,
                    scale)
            out.tofile(f)
            total += out.sum(dtype=np.float64)
    with open(os.path.splitext(a.out)[0] + '.sinoparams', 'w') as f:
        json.dump(sp, f, indent=2)
    print(f'Wrote {a.out}: {total:.4g} randoms (compare with the prompts)')


if __name__ == '__main__':
    main()
