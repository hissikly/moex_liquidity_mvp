import json, numpy as np, sys
sys.path.insert(0, '.')
import lri_core as core
import pandas as pd

df, use_lean, use_all, base, groups = core.build('data/obstats_MXM6_lri.jsonl')
use = use_lean

for H, mins in [(1, 5), (3, 15), (6, 30)]:
    y = core.make_target(df, H)
    ok = np.isfinite(y)
    d = df[ok].reset_index(drop=True)
    X = d[use]; yv = pd.Series(y[ok])
    n = len(yv); n_cal = max(50, int(n * 0.2))
    fit = np.arange(0, n - n_cal - H)
    cal = np.arange(n - n_cal, n)
    m = core.QModel().fit(X.iloc[fit], yv.iloc[fit])
    pc = m.predict(X.iloc[cal])
    yt = yv.iloc[cal].to_numpy()
    base_pred = X.iloc[cal]['lri'].to_numpy()   # baseline = "завтра как сегодня"
    mae_m = np.nanmean(np.abs(pc[0.5] - yt))
    mae_b = np.nanmean(np.abs(base_pred - yt))
    Q = core.cqr_offset(yt, pc[0.1], pc[0.9], target=0.8)
    cov = np.nanmean((yt >= pc[0.1] - Q) & (yt <= pc[0.9] + Q))
    print(f'Горизонт {mins} мин | backend={m.backend} | '
          f'улучшение над baseline: {100*(mae_b-mae_m)/mae_b:.1f}% | '
          f'попадание в интервал: {100*cov:.1f}%')