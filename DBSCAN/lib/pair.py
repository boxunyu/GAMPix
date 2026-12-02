"""Single source of truth for the matched (readout, truth) sample pair.

Why this module exists
----------------------
In the previous round the file paths and the pixel<->truth coordinate transform
were copy-pasted into 30+ scripts. When the sample was replaced, every copy was
silently wrong and it took a long time to notice. Anything that depends on
"which sample" or "how coordinates map" must live here, and other code imports
it — so swapping the sample is a one-file change.

Data identity (verify with `scripts/check_pair.py`)
---------------------------------------------------
truth    mc/g4_cv1_match/fullgeoanatruth-vd-reduced_g4_00.h5
         2 611 291 864 B, md5 7d83ca03cdea50a9c53f199ca4ca2f66
         8 835 154 segments, median 8827 per event
readout  detsim/detsim_sample/gampixpy_..._lowtrig_5mmpitch_presample.h5
         1 794 155 056 B, md5 4fdf5e73a9f486d4a10e7a1141513bec
         3 141 162 pixel hits, 888 947 tile hits, 1000 events
The pair matches at 100 % on `(event id, segment_id)`.

Geometry for THIS pair (do NOT reuse the old 900 / -1 / 589 numbers)
--------------------------------------------------------------------
    truth_y = pixel_y
    truth_z = pixel_x + 1046
    drift   = 325 - truth_x          (anode at x = 325 cm, v = 0.16 cm/us)

Calibration from the labels themselves gives v = 0.163 cm/us and anode
x = 329.6 cm; matched segments span x in [-325.1, 325.1], i.e. drift 0..650 cm.

WARNING -- two waveform fields, only one of them is data
-------------------------------------------------------
    raw waveform  = noiseless simulated waveform  (TRUTH -- never an input)
    waveform      = raw waveform + N(0, sigma = 50)  (the measured one)

`raw waveform` is non-negative and exactly zero after the pulse window;
the difference to `waveform` has mean 0.28 and std 49.85, uniform in tick.
An estimator may only use `waveform`. `raw waveform` is acceptable when
building the truth-derived target (e.g. the advisor's `cFraction`), not as a
feature -- using it inflates the apparent performance massively.
`start t` equals `trig t` exactly in this sample (the "3 ticks earlier" rule of
the older samples does not apply here).
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]

TRUTH = ROOT / 'mc/g4_cv1_match/fullgeoanatruth-vd-reduced_g4_00.h5'
READOUT = (ROOT / 'detsim/detsim_sample/'
           'gampixpy_fullgeoanatruth-vd-reduced_g4_00_2Mhz'
           '_segmentlabel_lowtrig_5mmpitch_presample.h5')

TRUTH_MD5 = '7d83ca03cdea50a9c53f199ca4ca2f66'
READOUT_MD5 = '4fdf5e73a9f486d4a10e7a1141513bec'

# --------------------------------------------------------------------------- #
# geometry / drift
# --------------------------------------------------------------------------- #
V_DRIFT = 0.16            # cm/us (nominal; labels calibrate 0.163)
ANODE_X = 325.0           # cm
TRUTH_Y_OFFSET = 0.0      # truth_y = pixel_y
TRUTH_Z_OFFSET = 1046.0   # truth_z = pixel_x + this

SEGMENT_FIELDS = ('segment_id', 'event_id', 'x', 'y', 'z', 't0_start', 'dE')
PIXEL_FIELDS = ('event id', 'pixel x', 'pixel y', 'trig t', 'start t', 'label')
TILE_FIELDS = ('event id', 'tile x', 'tile y', 'trig t', 'start t', 'label')

TILE_SIZE = 10.0            # cm
TILE_TIME_WINDOW = (-1.0, 10.0)   # her rule:  tile_start - 1 <= pixel_start < tile_start + 10


def pixel_to_truth(pixel_x, pixel_y):
    """Pixel-plane coordinates -> truth (y, z)."""
    return (np.asarray(pixel_y, dtype=np.float64) + TRUTH_Y_OFFSET,
            np.asarray(pixel_x, dtype=np.float64) + TRUTH_Z_OFFSET)


def drift_distance(truth_x):
    """Perpendicular distance from the anode plane, in cm."""
    return ANODE_X - np.asarray(truth_x, dtype=np.float64)


def arrival_time(t0_start, truth_x, v=V_DRIFT):
    """Charge arrival time at the anode, in us."""
    return np.asarray(t0_start, dtype=np.float64) + drift_distance(truth_x) / v


# --------------------------------------------------------------------------- #
# raw readers
# --------------------------------------------------------------------------- #
def read_fields(path, group, names, dtype=np.float64):
    """Read selected fields of a compound dataset without touching the others.

    Reading a whole `pixels` table allocates ~2 GB because of `waveform` and
    `attribution`; this reads only what is asked for.
    """
    out = {}
    with h5py.File(path, 'r') as f:
        d = f[group]
        available = set(d.dtype.names or ())
        for name in names:
            if name not in available:
                raise KeyError(f'{group} has no field {name!r}; '
                               f'available: {sorted(available)}')
            try:
                a = np.asarray(d.fields(name)[:])
            except Exception:
                a = np.asarray(d[:][name])
            out[name] = a.astype(dtype, copy=False) if a.ndim == 1 else a
    return out


# --------------------------------------------------------------------------- #
# truth segments, indexed by segment_id
# --------------------------------------------------------------------------- #
class SegmentTable:
    """`segment_id` -> per-segment truth values.

    `segment_id` is a global contiguous 0..N-1, so a plain lookup array is both
    simplest and fastest. float32 keeps the whole table around ~200 MB.
    """

    def __init__(self, path=TRUTH, fields=SEGMENT_FIELDS):
        seg = read_fields(path, 'segments', fields, dtype=np.float64)
        sid = seg['segment_id'].astype(np.int64)
        self.size = int(sid.max()) + 1
        if len(np.unique(sid)) != self.size:
            raise ValueError('segment_id is not contiguous; lookup arrays would waste memory')

        def scatter(values, dtype):
            arr = np.full(self.size, np.nan, dtype=dtype)
            arr[sid] = values
            return arr

        self.event = np.full(self.size, -1, dtype=np.int32)
        self.event[sid] = seg['event_id'].astype(np.int32)
        self.x = scatter(seg['x'], np.float32)
        self.y = scatter(seg['y'], np.float32)
        self.z = scatter(seg['z'], np.float32)
        self.t0 = scatter(seg['t0_start'], np.float32)
        self.dE = scatter(seg['dE'], np.float32)
        self._t_arr = None

    # -- convenience ------------------------------------------------------- #
    def in_range(self, ids):
        ids = np.asarray(ids)
        return (ids >= 0) & (ids < self.size)

    @property
    def t_arrival(self):
        """Arrival time at the anode for every segment (cached)."""
        if self._t_arr is None:
            self._t_arr = arrival_time(self.t0, self.x).astype(np.float32)
        return self._t_arr

    def per_event_counts(self):
        """Number of segments per event (only for events that have segments)."""
        ev = self.event[self.event >= 0]
        return np.bincount(ev)


# --------------------------------------------------------------------------- #
# readout pixels
# --------------------------------------------------------------------------- #
def load_pixels(events=None, with_waveform=False, fields=PIXEL_FIELDS, path=READOUT):
    """Load pixel hits, optionally restricted to a set of readout events.

    Parameters
    ----------
    events : sequence of int, optional
        Keep only these `event id` values.
    with_waveform : bool
        Also return `waveform` (n, 20) and `attribution` (n, 20, 3). These are
        large (~300 B/hit); only ask for them when the weighting is needed.

    Returns
    -------
    dict of numpy arrays keyed by the on-disk field names.
    """
    out = {}
    with h5py.File(path, 'r') as f:
        d = f['pixels']
        # index selection (not "read all then mask") keeps memory flat: h5py
        # only reads the selected rows, which matters for waveform fields.
        if events is None:
            sel = slice(None)
        else:
            ev = np.asarray(d.fields('event id')[:]).ravel()
            sel = np.flatnonzero(np.isin(ev, np.unique(np.asarray(events))))
        for name in fields:
            out[name] = np.asarray(d.fields(name)[sel])
        if with_waveform:
            out['waveform'] = np.asarray(d.fields('waveform')[sel])
            out['raw waveform'] = np.asarray(d.fields('raw waveform')[sel])
            out['attribution'] = np.asarray(d.fields('attribution')[sel])
    out['event id'] = out['event id'].ravel()
    out['label'] = out['label'].reshape(len(out['event id']), -1).astype(np.int32)
    return out


def load_tiles(events=None, with_waveform=False, fields=TILE_FIELDS, path=READOUT):
    """Same as `load_pixels` but for the 10 cm tile layer.

    Note: in this sample a tile's `start t` is `trig t - 1.5 us` (3 ticks),
    while for pixels the two are identical.
    """
    out = {}
    with h5py.File(path, 'r') as f:
        d = f['tiles']
        if events is None:
            sel = slice(None)
        else:
            ev = np.asarray(d.fields('event id')[:]).ravel()
            sel = np.flatnonzero(np.isin(ev, np.unique(np.asarray(events))))
        for name in fields:
            out[name] = np.asarray(d.fields(name)[sel])
        if with_waveform:
            out['waveform'] = np.asarray(d.fields('waveform')[sel])
            out['raw waveform'] = np.asarray(d.fields('raw waveform')[sel])
            out['attribution'] = np.asarray(d.fields('attribution')[sel])
    out['event id'] = out['event id'].ravel()
    out['label'] = out['label'].reshape(len(out['event id']), -1).astype(np.int32)
    return out


def match_tile_id(event, pixel_x, pixel_y, pixel_start_t,
                  tile_event, tile_x, tile_y, tile_start_t,
                  tile_size=TILE_SIZE, window=TILE_TIME_WINDOW):
    """Advisor's tile -> pixel association (clusterPixels_v1 cells 10-13).

    A pixel belongs to the 10x10 cm cell that contains it. Among the tile hits
    of that cell whose start time satisfies
        tile_start + window[0] <= pixel_start < tile_start + window[1],
    the **latest** one is kept (her `sort_values(... ascending=[True, False])`
    followed by `drop_duplicates`).

    Returns
    -------
    tile_index : (n_pixels,) int64, -1 where no tile qualifies.
    """
    event = np.asarray(event)
    # cell edges: tiles are centred on a regular grid, pixels fall inside cells
    x_lo = np.nanmin(tile_x) - tile_size / 2
    y_lo = np.nanmin(tile_y) - tile_size / 2
    pix_cx = np.floor((np.asarray(pixel_x) - x_lo) / tile_size).astype(np.int64)
    pix_cy = np.floor((np.asarray(pixel_y) - y_lo) / tile_size).astype(np.int64)
    tile_cx = np.rint((np.asarray(tile_x) - (x_lo + tile_size / 2)) / tile_size).astype(np.int64)
    tile_cy = np.rint((np.asarray(tile_y) - (y_lo + tile_size / 2)) / tile_size).astype(np.int64)

    p = pd.DataFrame({'event': event, 'cx': pix_cx, 'cy': pix_cy,
                      't': np.asarray(pixel_start_t),
                      'pidx': np.arange(len(event))})
    t = pd.DataFrame({'event': np.asarray(tile_event), 'cx': tile_cx, 'cy': tile_cy,
                      'tile_t': np.asarray(tile_start_t),
                      'tidx': np.arange(len(tile_event))})
    cand = p.merge(t, on=['event', 'cx', 'cy'], how='left')
    ok = ((cand['tile_t'] + window[0] <= cand['t'])
          & (cand['t'] < cand['tile_t'] + window[1]))
    cand = (cand[ok]
            .sort_values(['pidx', 'tile_t'], ascending=[True, False])
            .drop_duplicates('pidx'))
    out = np.full(len(event), -1, dtype=np.int64)
    out[cand['pidx'].to_numpy()] = cand['tidx'].to_numpy()
    return out


def fit_gaussian(waveform, tick_us=0.5, n_iter=15, sigma_bounds=(0.15, 6.0),
                 mu_pad=2.0):
    """Vectorised least-squares fit of f(t) = A exp(-(t-mu)^2 / (2 sigma^2)).

    Mirrors the advisor's `torch_gaussian_fit_no_offset` (amplitude / mean /
    width, no offset term, x = 0 .. (n-1)*tick_us) but solved with damped
    Gauss-Newton instead of Adam, so millions of hits are affordable.

    Must be applied to the **measured** `waveform` (see the module warning).

    Returns
    -------
    (amp, mu, sigma, rmse) : four (n_hits,) float64 arrays.
    """
    y = np.asarray(waveform, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError('waveform must be (n_hits, n_ticks)')
    n, m = y.shape
    t = np.arange(m) * tick_us

    amp = np.maximum(y.max(axis=1), 1.0)
    mu = t[np.argmax(y, axis=1)].astype(np.float64)
    sigma = np.full(n, 1.0)
    lam = 1e-3
    eye = np.eye(3)[None, :, :]
    lo_mu, hi_mu = t[0] - mu_pad, t[-1] + mu_pad

    for _ in range(n_iter):
        d = t[None, :] - mu[:, None]
        sd = sigma[:, None]
        g = np.exp(-0.5 * (d / sd) ** 2)
        f = amp[:, None] * g
        r = f - y
        J = np.stack([g, f * d / sd ** 2, f * d * d / sd ** 3], axis=2)
        JtJ = np.einsum('nmi,nmj->nij', J, J)
        Jtr = np.einsum('nmi,nm->ni', J, r)
        diag = np.einsum('nii->ni', JtJ)
        JtJ = JtJ + eye * (lam * diag + 1e-6)[:, None, :]
        step = -np.linalg.solve(JtJ, Jtr[:, :, None])[:, :, 0]
        amp = np.maximum(amp + step[:, 0], 0.0)
        mu = np.clip(mu + step[:, 1], lo_mu, hi_mu)
        sigma = np.clip(sigma + step[:, 2], *sigma_bounds)

    d = t[None, :] - mu[:, None]
    f = amp[:, None] * np.exp(-0.5 * (d / sigma[:, None]) ** 2)
    rmse = np.sqrt(np.mean((f - y) ** 2, axis=1))
    return amp, mu, sigma, rmse


# --------------------------------------------------------------------------- #
# cluster (DBSCAN) -- baseline parameters of the advisor's pipeline
# --------------------------------------------------------------------------- #
def dbscan_clusters(event, x, y, t, space_scale=0.5, time_scale=0.8,
                    eps=1.5, min_samples=1):
    """DBSCAN per readout event on the normalised (x, y, t) triple.

    Returns an integer cluster id per hit, unique within (event, cluster).
    """
    from sklearn.cluster import DBSCAN

    event = np.asarray(event)
    x = np.asarray(x, dtype=np.float64) / space_scale
    y = np.asarray(y, dtype=np.float64) / space_scale
    t = np.asarray(t, dtype=np.float64) / time_scale
    cluster = np.full(len(event), -1, dtype=np.int32)
    for ev in np.unique(event):
        idx = np.flatnonzero(event == ev)
        X = np.column_stack([x[idx], y[idx], t[idx]])
        cluster[idx] = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    return cluster


# --------------------------------------------------------------------------- #
# per-(hit, label slot) weights
# --------------------------------------------------------------------------- #
def weights_uniform(label):
    """Every valid label slot counts once."""
    return (np.asarray(label) >= 0).astype(np.float64)


def weights_energy(label, dE):
    """Weight = the truth `dE` of the segment that slot points to.

    NOT usable on data (dE is Geant4 truth); kept as a reference only.
    """
    label = np.asarray(label)
    w = np.zeros(label.shape, dtype=np.float64)
    ok = label >= 0
    w[ok] = np.asarray(dE)[label[ok]]
    return w


def weights_charge(raw_waveform, attribution):
    """Fraction of the hit's charge attributed to each label slot.

    This is the advisor's `per_label_cfraction`:
        w = sum_t (raw_waveform * attribution) / sum_t raw_waveform

    The three slots of one hit sum to ~1 (median 0.97), so every hit carries the
    same total weight. Individual slots may come out <0 or >1 because the
    decomposition is noisy.
    """
    wf = np.asarray(raw_waveform, dtype=np.float64)
    at = np.asarray(attribution, dtype=np.float64)
    denom = wf.sum(axis=1)
    denom = np.where(denom == 0, 1.0, denom)
    return (wf[:, :, None] * at).sum(axis=1) / denom[:, None]


def charge_raw(raw_waveform):
    """Total raw charge of the hit -- the advisor's `charge_raw`."""
    return np.asarray(raw_waveform, dtype=np.float64).sum(axis=1)


# --------------------------------------------------------------------------- #
# cluster -> per-segment weights -> weighted mean / std of a truth coordinate
# --------------------------------------------------------------------------- #
def per_cluster_segment(event, cluster, label, weight, per_hit_charge=None):
    """Aggregate per-(hit, slot) weights into per-(cluster, segment) rows.

    Parameters
    ----------
    event, cluster : (n_hits,) per-hit identifiers
    label   : (n_hits, n_slots) segment ids, -1 for empty slots
    weight  : (n_hits, n_slots) per-slot weight (`weights_*`)
    per_hit_charge : (n_hits,) optional total charge of each hit

    With `per_hit_charge` given, the per-segment value is the **charge-weighted
    mean** fraction used by the advisor's `combine_segment`:
        w = sum_hits(w * charge) / sum_hits(charge)
    Without it, the weights of one segment inside a cluster are simply summed.

    Returns a DataFrame with columns: event, cluster, seg, w, n_hits.
    """
    lab = np.asarray(label)
    ns = 1 if lab.ndim == 1 else lab.shape[1]
    ev_f = np.repeat(np.asarray(event), ns)
    cl_f = np.repeat(np.asarray(cluster), ns)
    lab_f = lab.ravel()
    w_f = np.asarray(weight, dtype=np.float64).ravel()

    m = lab_f >= 0
    ev_f, cl_f, lab_f, w_f = ev_f[m], cl_f[m], lab_f[m], w_f[m]
    keys = ['event', 'cluster', 'seg']
    cols = {'event': ev_f, 'cluster': cl_f, 'seg': lab_f, 'w': w_f}

    if per_hit_charge is None:
        df = pd.DataFrame(cols)
        return (df.groupby(keys, as_index=False)
                  .agg(w=('w', 'sum'), n_hits=('seg', 'size')))

    ch_f = np.repeat(np.asarray(per_hit_charge, dtype=np.float64), ns)[m]
    cols['charge'] = ch_f
    cols['wc'] = w_f * ch_f
    df = pd.DataFrame(cols)
    g = (df.groupby(keys, as_index=False)
           .agg(wc=('wc', 'sum'), charge=('charge', 'sum'), n_hits=('seg', 'size')))
    g['w'] = np.where(g['charge'] > 0, g['wc'] / g['charge'], 0.0)
    return g.drop(columns=['wc', 'charge'])


def weighted_stats(table, seg_values, min_segments=2):
    """Weighted mean and population std of `seg_values[segment_id]` per cluster.

    Parameters
    ----------
    table : DataFrame from `per_cluster_segment` (columns event, cluster, seg, w)
    seg_values : (n_segments,) truth coordinate indexed by segment_id

    Returns a DataFrame with columns
        event, cluster, n_seg, sum_w, mean, sigma
    `sigma` is the weighted population std around the weighted mean — the
    quantity the whole exercise is about.
    """
    seg_values = np.asarray(seg_values)
    seg = table['seg'].to_numpy()
    keep = (seg >= 0) & (seg < len(seg_values))
    t = table.loc[keep].copy()
    t['x'] = seg_values[t['seg'].to_numpy()].astype(np.float64)
    t = t[np.isfinite(t['x'])]
    t['wx'] = t['w'] * t['x']
    t['wxx'] = t['w'] * t['x'] * t['x']

    g = (t.groupby(['event', 'cluster'])
          .agg(n_seg=('seg', 'size'), sum_w=('w', 'sum'),
               swx=('wx', 'sum'), swxx=('wxx', 'sum')))
    g = g[(g['n_seg'] >= min_segments) & (g['sum_w'] > 0)]
    mean = g['swx'] / g['sum_w']
    var = np.maximum(g['swxx'] / g['sum_w'] - mean ** 2, 0.0)
    return pd.DataFrame({
        'event': g.index.get_level_values(0),
        'cluster': g.index.get_level_values(1),
        'n_seg': g['n_seg'].to_numpy(),
        'sum_w': g['sum_w'].to_numpy(),
        'mean': mean.to_numpy(),
        'sigma': np.sqrt(var).to_numpy(),
    })


def cluster_stats(event, cluster, label, weight, seg_x, min_segments=2):
    """Plain-sum variant: `per_cluster_segment` + `weighted_stats`."""
    table = per_cluster_segment(event, cluster, label, weight)
    return weighted_stats(table, seg_x, min_segments)


def sigma_summary(sigma, edges=(1, 10, 100)):
    """Compact report of a sigma distribution (median + tail fractions)."""
    s = np.asarray(sigma, dtype=float)
    s = s[np.isfinite(s)]
    out = {'n': len(s), 'median': float(np.median(s)) if len(s) else np.nan}
    for e in edges:
        out[f'frac_gt_{e}cm'] = float(np.mean(s > e)) if len(s) else np.nan
    return out
