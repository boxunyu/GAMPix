"""Rebuild the five NN features of the reference notebook as literally as possible.

Reference definitions (clusterPixels_v3 cells 32-62):

    noise = 50, threshold = 3*noise = 150
    charge       = waveform.sum()                       # NOT raw waveform
    charge_3sd   = waveform[waveform >= 150].sum()
    charge_tile       = sum over the cluster's unique tiles of `charge`
    charge_3sd_pixel  = sum over the cluster's pixel hits of `charge_3sd`
    r_charge_3sd      = charge_3sd_pixel / charge_tile
    dQdn              = charge_tile / n_pixels
    fit_sigma_tile    = charge-weighted mean of the per-tile Gaussian `fit_sigma`

The last one needs the reference PyTorch Gaussian fit. It is replaced here by the
charge-weighted RMS width of the tile waveform (`width_tile`), the closest
available quantity, and the substitution is flagged in the output.

Also writes our own feature set into the same table so the comparison script can
use one file.

    python3 scripts/original_features.py --events 1000 --save data/features_original.npz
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

NOISE = 50.0
THRESHOLD = 3 * NOISE
TICK_US = 0.5


def rms_width(waveform, tick_us=TICK_US):
    w = np.clip(np.asarray(waveform, dtype=np.float64), 0.0, None)
    s = w.sum(axis=1, keepdims=True)
    p = np.where(s > 0, w / np.where(s > 0, s, 1.0), 1.0 / w.shape[1])
    t = (np.arange(w.shape[1]) - 0.5 * (w.shape[1] - 1)) * tick_us
    m = (p * t).sum(axis=1)
    v = (p * t * t).sum(axis=1)
    return np.sqrt(np.maximum(v - m * m, 0.0))


def threshold_width(waveform, thr=THRESHOLD, tick_us=TICK_US):
    """Charge-weighted RMS of (waveform - thr) over the samples above threshold.

    Measured waveforms carry sigma ~ 50 per tick of noise, so the plain RMS is
    noise-dominated (corr with drift only +0.37); restricting to the samples
    above 3 sigma recovers corr ~ +0.61. The noiseless `raw waveform` would give
    +0.94, but using it would leak truth information.
    """
    w = np.clip(np.asarray(waveform, dtype=np.float64) - thr, 0.0, None)
    s = w.sum(axis=1, keepdims=True)
    p = np.where(s > 0, w / np.where(s > 0, s, 1.0), 1.0 / w.shape[1])
    t = (np.arange(w.shape[1]) - 0.5 * (w.shape[1] - 1)) * tick_us
    m = (p * t).sum(axis=1)
    v = (p * t * t).sum(axis=1)
    return np.sqrt(np.maximum(v - m * m, 0.0))


def above_threshold_sum(waveform, thr=THRESHOLD):
    w = np.asarray(waveform, dtype=np.float64)
    return np.where(w >= thr, w, 0.0).sum(axis=1)


def chunk(events, seg):
    pix = pair.load_pixels(events=events, with_waveform=True)
    if len(pix['event id']) == 0:
        return None
    til = pair.load_tiles(events=events, with_waveform=True)

    event = pix['event id']
    cluster = pair.dbscan_clusters(event, pix['pixel x'], pix['pixel y'],
                                   pix['start t'])
    tile_idx = pair.match_tile_id(event, pix['pixel x'], pix['pixel y'],
                                  pix['start t'],
                                  til['event id'], til['tile x'], til['tile y'],
                                  til['start t'])

    # ---- reference quantities, on `waveform` ------------------------------ #
    q_pix = pix['waveform'].sum(axis=1)                    # charge
    q3_pix = above_threshold_sum(pix['waveform'])          # charge_3sd
    w_pix = threshold_width(pix['waveform'])
    q_til = til['waveform'].sum(axis=1)
    q3_til = above_threshold_sum(til['waveform'])
    w_til = threshold_width(til['waveform'])

    df = pd.DataFrame({'event': event, 'cluster': cluster, 'q': q_pix,
                       'q3': q3_pix, 'qw': w_pix * q_pix, 'tile': tile_idx})
    out = (df.groupby(['event', 'cluster'], as_index=False)
             .agg(n_pixels=('q', 'size'), charge_pixel=('q', 'sum'),
                  charge_3sd_pixel=('q3', 'sum'), _qw=('qw', 'sum')))
    out['width_pixel'] = out['_qw'] / out['charge_pixel']
    out = out.drop(columns=['_qw'])

    uniq = (df.loc[df['tile'] >= 0, ['event', 'cluster', 'tile']]
              .drop_duplicates())
    tidx = uniq['tile'].to_numpy()
    uniq = uniq.assign(q=q_til[tidx], q3=q3_til[tidx], qw=w_til[tidx] * q_til[tidx])
    tg = (uniq.groupby(['event', 'cluster'], as_index=False)
              .agg(n_tiles=('tile', 'size'), charge_tile=('q', 'sum'),
                   charge_3sd_tile=('q3', 'sum'), _qw=('qw', 'sum')))
    tg['width_tile'] = tg['_qw'] / tg['charge_tile']
    out = out.merge(tg.drop(columns=['_qw']), on=['event', 'cluster'], how='left')

    # ---- reference cluster-level features --------------------------------- #
    out['r_charge_3sd'] = out['charge_3sd_pixel'] / out['charge_tile']
    out['dQdn'] = out['charge_tile'] / out['n_pixels']
    out['fit_sigma_tile_proxy'] = out['width_tile']     # stands in for the reference fit

    # ---- truth drift ------------------------------------------------------ #
    cfrac = pair.weights_charge(pix['raw waveform'], pix['attribution'])
    ch = pair.charge_raw(pix['raw waveform'])
    stats = pair.weighted_stats(
        pair.per_cluster_segment(event, cluster, pix['label'], cfrac,
                                 per_hit_charge=ch),
        pair.drift_distance(seg.x), min_segments=1)
    out = out.merge(stats[['event', 'cluster', 'n_seg', 'sigma']],
                    on=['event', 'cluster'], how='left')
    out['drift'] = out.merge(stats[['event', 'cluster', 'mean']],
                             on=['event', 'cluster'], how='left')['mean']
    return out


def main(n_events, chunk_size, save_path):
    t0 = time.time()
    seg = pair.SegmentTable()
    parts = []
    for start in range(0, n_events, chunk_size):
        events = np.arange(start, min(start + chunk_size, n_events))
        part = chunk(events, seg)
        if part is None:
            continue
        parts.append(part)
        print(f'  chunk {events[0]:>4}-{events[-1]:<4} {len(part):>7,} clusters '
              f'{time.time() - t0:6.1f} s  rss '
              f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024:.2f} GB',
              flush=True)
    df = pd.concat(parts, ignore_index=True)
    print(f'\nclusters: {len(df):,}  ({(time.time() - t0):.1f} s)')
    ok = np.isfinite(df['drift']) & (df['drift'] >= 0)
    for c in ['r_charge_3sd', 'dQdn', 'fit_sigma_tile_proxy', 'width_pixel']:
        v = df.loc[ok, c]
        good = np.isfinite(v)
        print(f'  corr({c:22s}, drift) = '
              f'{np.corrcoef(v[good], df.loc[ok, "drift"][good])[0, 1]:+.3f}')

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        cols = ['event', 'cluster', 'n_pixels', 'n_tiles', 'charge_pixel',
                'charge_3sd_pixel', 'charge_tile', 'charge_3sd_tile',
                'r_charge_3sd', 'dQdn', 'fit_sigma_tile_proxy',
                'width_pixel', 'width_tile', 'n_seg', 'sigma', 'drift']
        np.savez_compressed(save_path, **{c: df[c].to_numpy() for c in cols})
        print(f'saved {save_path}')
    print(f'peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024:.2f} GB')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--events', type=int, default=1000)
    ap.add_argument('--chunk', type=int, default=50)
    ap.add_argument('--save', default='data/features_original.npz')
    a = ap.parse_args()
    main(a.events, a.chunk, a.save)
