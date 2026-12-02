"""Final drift-distance model: all 14 features, both models, with diagnostics.

    python3 scripts/train_drift_final.py     -> data/drift_final.npz

Trains the gradient-boosting model on the whole training block and the
advisor's MLP(100, 50) on a 150 k subsample (it does not scale), then stores the
held-out predictions and per-bin resolution summaries for plotting.
"""

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, 'scripts')
from features import ALL, HER5, CO, SHAPE, EXTRA

CSV = ('reference/gampixpy_fullgeoanatruth-vd-reduced_g4_00_2Mhz'
       '_segmentlabel_lowtrig_5mmpitch_presample_dbscan.csv')
BIN = 25.0


def load():
    her = pd.read_csv(CSV, usecols=['event id', 'cluster', 'drift_d'] + HER5)
    her = her.rename(columns={'event id': 'event', 'drift_d': 'drift'})
    co = pd.read_csv('data/coadd_width.csv')[['event', 'cluster'] + CO + SHAPE + EXTRA]
    df = her.merge(co, on=['event', 'cluster']).replace([np.inf, -np.inf], np.nan)
    ok = (np.isfinite(df[ALL + ['drift']]).all(axis=1)
          & (df['drift'] >= 0) & (df['drift'] <= 650))
    return df.loc[ok].reset_index(drop=True)


def table(true, pred, width=BIN):
    bins = np.arange(0, 650 + width, width)
    idx = np.digitize(true, bins) - 1
    rows = []
    for i in range(len(bins) - 1):
        m = idx == i
        if m.sum() < 20:
            continue
        r = pred[m] - true[m]
        q16, q50, q84 = np.percentile(r, [16, 50, 84])
        rows.append([0.5 * (bins[i] + bins[i + 1]), int(m.sum()), q50,
                     q50 - q16, q84 - q50, q84 - q16])
    return np.array(rows)


def main():
    df = load()
    ev = df['event'].to_numpy()
    y = df['drift'].to_numpy(float)
    X = df[ALL].to_numpy(float)
    tr, te = ev < 400, ev >= 400
    print(f'clusters {len(df):,}  train {tr.sum():,}  test {te.sum():,}  '
          f'({len(ALL)} features)')

    out = {'true': y[te], 'features': np.array(ALL)}
    for name in ('HGB', 'MLP'):
        t0 = time.time()
        if name == 'HGB':
            m = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                min_samples_leaf=40, early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=30, random_state=42).fit(X[tr], y[tr])
            pred = m.predict(X[te])
            note = 'all training clusters'
        else:
            rng = np.random.default_rng(0)
            sub = rng.choice(np.flatnonzero(tr), size=min(150000, tr.sum()), replace=False)
            sc = StandardScaler().fit(X[sub])
            m = MLPRegressor(hidden_layer_sizes=(100, 50), activation='relu',
                             solver='adam', learning_rate_init=0.001, max_iter=300,
                             random_state=42, early_stopping=True,
                             n_iter_no_change=20, validation_fraction=0.1).fit(
                                 sc.transform(X[sub]), y[sub])
            pred = m.predict(sc.transform(X[te]))
            note = f'150 k subsample, {m.n_iter_} epochs'
        r = pred - y[te]
        r2 = 1 - np.mean(r ** 2) / np.var(y[te])
        print(f'  {name}: R² = {r2:.4f}, median |res| = {np.median(np.abs(r)):.2f} cm '
              f'({note}, {time.time() - t0:.0f} s)')
        out[f'pred_{name}'] = pred
        out[f'table_{name}'] = table(y[te], pred)
        out[f'r2_{name}'] = r2

    np.savez_compressed('data/drift_final.npz', **out)
    print('saved data/drift_final.npz')


if __name__ == '__main__':
    main()
