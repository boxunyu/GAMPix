"""Coadd the waveforms inside a cluster, then measure the width.

Per-hit width measurements are noise limited (noise sigma = 50 per tick, median
pulse amplitude ~156, SNR ~ 3), so sigma(per hit) correlates with the true width
only at 0.23. The diffusion width is a property of the *charge cloud*, so summing
the hits of a cluster -- aligned on their own thresholded centroid -- raises the
SNR by sqrt(N) without changing the width.

Every hit's samples are placed on a common fine time grid (0.125 us) relative to
its centroid, accumulated with `np.add.at`, and a Gaussian is fitted to the
coadded pulse.

    python3 scripts/coadd_width.py --events 100
"""

import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import pair  # noqa: E402

THR = 50.0           # alignment threshold. The pixel *trigger* threshold is far
                     # below 3 sigma (44.7 % of triggered hits never reach 150),
                     # so 150 would leave 10 % of clusters without a single
                     # alignable hit; 50 leaves 2.3 %.
TICK = 0.5           # us per sample
OVERSAMPLE = 4
HALF_WINDOW = 10.0   # us on each side of the centroid


def coadd(waveform, group, n_groups, thr=THR, tick=TICK,
          oversample=OVERSAMPLE, half=HALF_WINDOW):
    """Accumulate hits onto a common fine grid aligned on each hit's centroid.

    Returns (coadded (n_groups, n_fine), dt).
    """
    waveform = np.asarray(waveform, dtype=np.float64)
    nh, m = waveform.shape
    w = np.clip(waveform - thr, 0.0, None)
    s = w.sum(axis=1)
    ok = s > 0
    t = np.arange(m) * tick
    cent = np.where(ok, (w * t).sum(axis=1) / np.where(ok, s, 1.0), 0.0)

    dt = tick / oversample
    n_fine = int(round(2 * half / dt)) + 1
    out = np.zeros((n_groups, n_fine), dtype=np.float64)

    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return out, dt
    # sample positions in fine-bin units
    p = (t[None, :] - cent[idx][:, None] + half) / dt
    val = waveform[idx]
    groups = np.broadcast_to(np.asarray(group)[idx][:, None], p.shape)
    # a tent kernel of half-width R bins (= one sample spacing) reproduces the
    # linearly interpolated pulse and does not leave gaps when a sample lands
    # exactly on a bin edge; the previous two-bin splat did.
    R = max(int(round(tick / dt)), 1)
    base = np.floor(p).astype(np.int64)
    for o in range(-R, R + 1):
        b = base + o
        wgt = 1.0 - np.abs(b - p) / R
        good = (wgt > 0) & (b >= 0) & (b < n_fine)
        if not good.any():
            continue
        np.add.at(out, (groups[good], b[good]), (val * wgt)[good])
    return out, dt
    p = (t[None, :] - cent[idx][:, None] + half) / dt
    b = np.floor(p).astype(np.int64)
    f = p - b
    val = waveform[idx]
    groups = np.broadcast_to(np.asarray(group)[idx][:, None], b.shape)
    good = (b >= 0) & (b < n_fine - 1)
    np.add.at(out, (groups[good], b[good]), (val * (1.0 - f))[good])
    np.add.at(out, (groups[good], (b + 1)[good]), (val * f)[good])
    return out, dt


def shape_features(co, dt):
    """Shape of the coadded pulse: FWHM, rise time (10-90 %) and skewness.

    The diffusion width is not the only thing diffusion does to the pulse shape;
    these are cheap, fit-free complements to the Gaussian sigma.
    """
    w = np.clip(np.asarray(co, dtype=np.float64), 0.0, None)
    tot = w.sum(axis=1, keepdims=True)
    p = np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), 1.0 / w.shape[1])
    t = np.arange(w.shape[1]) * dt
    peak = w.max(axis=1)
    # FWHM: width of the region above half maximum
    above = w >= 0.5 * np.maximum(peak[:, None], 1e-9)
    fwhm = above.sum(axis=1) * dt
    # rise time between the 10 % and 90 % quantiles of the charge (vectorised)
    cdf = np.cumsum(p, axis=1)
    fl = np.arange(len(w))

    def crossing(q):
        i1 = np.maximum((cdf >= q).argmax(axis=1), 0)
        i0 = np.maximum(i1 - 1, 0)
        c0, c1 = cdf[fl, i0], cdf[fl, i1]
        frac = np.where(c1 > c0, (q - c0) / np.maximum(c1 - c0, 1e-12), 0.0)
        return t[i0] + frac * (t[i1] - t[i0])

    rise = crossing(0.90) - crossing(0.10)
    # skewness
    m1 = (p * t).sum(axis=1)
    m2 = np.maximum((p * t * t).sum(axis=1) - m1 * m1, 0.0)
    m3 = (p * t ** 3).sum(axis=1) - 3 * m1 * (p * t * t).sum(axis=1) + 2 * m1 ** 3
    skew = np.where(m2 > 0, m3 / np.maximum(m2, 1e-12) ** 1.5, 0.0)
    return {'peak': peak, 'fwhm': fwhm, 'rise': rise, 'skew': skew}


def main(n_events, chunk=25, thr=THR, tag=''):
    t0 = time.time()
    seg = pair.SegmentTable()
    rows = []
    for start in range(0, n_events, chunk):
        events = np.arange(start, min(start + chunk, n_events))
        pix = pair.load_pixels(events=events, with_waveform=True)
        til = pair.load_tiles(events=events, with_waveform=True)
        if len(pix['event id']) == 0:
            continue

        cluster = pair.dbscan_clusters(pix['event id'], pix['pixel x'],
                                       pix['pixel y'], pix['start t'])
        tile_of_pixel = pair.match_tile_id(
            pix['event id'], pix['pixel x'], pix['pixel y'], pix['start t'],
            til['event id'], til['tile x'], til['tile y'], til['start t'])

        key = (pd.DataFrame({'event': pix['event id'], 'cluster': cluster})
                 .drop_duplicates().sort_values(['event', 'cluster'])
                 .reset_index(drop=True))
        key['cid'] = np.arange(len(key))
        cid = key.set_index(['event', 'cluster']).loc[
            list(zip(pix['event id'], cluster)), 'cid'].to_numpy()

        # ---- pixel coadd -------------------------------------------------- #
        co_pix, dt = coadd(pix['waveform'], cid, len(key), thr=thr)
        amp_p, _, sig_p, _ = pair.fit_gaussian(co_pix, tick_us=dt)

        # ---- tile coadd (each unique tile of a cluster counted once) ------ #
        pairs = (pd.DataFrame({'cid': cid, 'tile': tile_of_pixel})
                   .query('tile >= 0').drop_duplicates())
        co_til, dt_t = coadd(til['waveform'][pairs['tile'].to_numpy()],
                             pairs['cid'].to_numpy(), len(key), thr=thr)
        amp_t, _, sig_t, _ = pair.fit_gaussian(co_til, tick_us=dt_t)

        key['n_pixels'] = np.bincount(cid, minlength=len(key))
        key['n_tiles'] = np.bincount(pairs['cid'].to_numpy(), minlength=len(key))
        key['sig_pix_coadd'] = sig_p
        key['amp_pix_coadd'] = amp_p
        for k, v in shape_features(co_pix, dt).items():
            key[f'{k}_pix'] = v
        for k, v in shape_features(co_til, dt_t).items():
            key[f'{k}_til'] = v
        key['sig_til_coadd'] = sig_t
        key['amp_til_coadd'] = amp_t

        cfrac = pair.weights_charge(pix['raw waveform'], pix['attribution'])
        stats = pair.weighted_stats(
            pair.per_cluster_segment(pix['event id'], cluster, pix['label'], cfrac,
                                     per_hit_charge=pair.charge_raw(pix['raw waveform'])),
            pair.drift_distance(seg.x), min_segments=1)
        key = key.merge(stats[['event', 'cluster', 'mean']],
                        on=['event', 'cluster'], how='left')
        key['drift'] = key['mean']
        rows.append(key)
        print(f'  chunk {events[0]:>4}-{events[-1]:<4} clusters={len(key):>7,} '
              f'{time.time() - t0:6.1f} s', flush=True)

    df = pd.concat(rows, ignore_index=True)
    ok = np.isfinite(df['drift']) & (df['drift'] >= 0)
    print(f'\nclusters: {len(df):,}')
    for col, cond, label in [
            ('sig_pix_coadd', df['n_pixels'] >= 2, 'pixel coadd, n_pixels>=2'),
            ('sig_pix_coadd', df['n_pixels'] >= 4, 'pixel coadd, n_pixels>=4'),
            ('sig_til_coadd', df['n_tiles'] >= 1, 'tile  coadd, n_tiles>=1')]:
        m = ok & cond & np.isfinite(df[col]) & (df[col] > 0)
        if m.sum() > 100:
            print(f'  corr({label:26s}, drift) = '
                  f'{np.corrcoef(df[col][m], df["drift"][m])[0, 1]:+.3f}  (n={m.sum():,})')
    print('\nreference: per-hit measured width pixel +0.04 / tile +0.36, '
          'noiseless truth +0.94')
    empty = int((df['amp_pix_coadd'] <= 1).sum())
    print(f'\nclusters without any alignable pixel hit: {empty:,} '
          f'({empty / len(df) * 100:.1f} %)')
    Path('data').mkdir(exist_ok=True)
    out = f'data/coadd_width{tag}.csv'
    df.to_csv(out, index=False)
    print(f'saved {out}')
    print(f'peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024:.2f} GB')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--events', type=int, default=100)
    ap.add_argument('--chunk', type=int, default=25)
    ap.add_argument('--thr', type=float, default=THR,
                    help='alignment threshold in ADC-like units (default 150)')
    ap.add_argument('--tag', default='', help='suffix for the output csv')
    a = ap.parse_args()
    main(a.events, a.chunk, a.thr, a.tag)
