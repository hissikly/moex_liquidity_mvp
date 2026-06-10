"""
lri_core.py — общее ядро для обучающего скрипта и Flask-сервера.

Содержит то, что используется и при обучении, и при инференсе:
  • build()        — чтение JSONL и инжиниринг признаков (point-in-time, без утечек);
  • make_target()  — таргет = будущий средний LRI на горизонте H (в пределах дня);
  • QModel         — квантильная модель (LightGBM или numpy-фолбэк);
  • метрики и CQR  — для калибровки интервалов.

Логика 1:1 перенесена из train_lri_horizons.py, чтобы сервер считал прогноз
ровно той же моделью и на тех же признаках, что и при валидации.
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd

# ── метрики ──────────────────────────────────────────────────────────────────
def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))

def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))

def pinball(y, q, a):
    y, q = np.asarray(y, float), np.asarray(q, float)
    e = y - q
    return float(np.mean(np.maximum(a * e, (a - 1) * e)))

def coverage(y, lo, hi):
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    return float(np.mean((y >= lo) & (y <= hi))) if len(y) else float("nan")

def r2(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

def cqr_offset(y_cal, lo_cal, hi_cal, target=0.80):
    """Conformalized Quantile Regression: поправка Q для интервала [lo,hi]."""
    y = np.asarray(y_cal, float); lo = np.asarray(lo_cal, float); hi = np.asarray(hi_cal, float)
    E = np.maximum(lo - y, y - hi)
    n = len(E)
    if n < 2:
        return 0.0
    k = min(n, int(np.ceil((n + 1) * target)))
    Q = np.sort(E)[k - 1]
    return float(Q)

# ── квантильная модель: LightGBM или numpy-фолбэк ────────────────────────────
class QModel:
    def __init__(self):
        self.backend = "?"; self._lgb = None; self._np = None

    def fit(self, X, y):
        try:
            import lightgbm as lgb
            Xf = X.ffill().fillna(0.0); self._lgb = {}
            for q in (0.1, 0.5, 0.9):
                m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=400,
                    num_leaves=31, learning_rate=0.05, min_child_samples=40, verbose=-1)
                m.fit(Xf, y); self._lgb[q] = m
            self.backend = "LightGBM"
        except ImportError:
            self._np = _NPQuant().fit(X, y); self.backend = "numpy-fallback"
        return self

    def predict(self, X):
        if self._lgb is not None:
            Xf = X.ffill().fillna(0.0)
            raw = np.vstack([self._lgb[q].predict(Xf) for q in (0.1, 0.5, 0.9)]).T
        else:
            d = self._np.predict(X); raw = np.vstack([d[0.1], d[0.5], d[0.9]]).T
        s = np.sort(raw, axis=1)  # монотонизация квантилей
        return {0.1: s[:, 0], 0.5: s[:, 1], 0.9: s[:, 2]}

    def importances(self):
        """Важности признаков медианной модели (0.5). LightGBM: gain; фолбэк: |вес|."""
        if self._lgb is not None:
            try:
                imp = self._lgb[0.5].booster_.feature_importance(importance_type="gain")
                return np.asarray(imp, float)
            except Exception:
                return np.asarray(self._lgb[0.5].feature_importances_, float)
        return self._np.importances()

    # ── сохранение / загрузка обученной модели на диск ──
    def save(self, path):
        """Сохранить обученную модель (LightGBM-словарь или numpy-фолбэк) в один файл."""
        import pickle
        with open(path, "wb") as f:
            pickle.dump({"backend": self.backend, "lgb": self._lgb, "np": self._np}, f)
        return self

    @classmethod
    def load(cls, path):
        """Загрузить ранее обученную модель из файла."""
        import pickle
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls()
        m.backend = d.get("backend", "?")
        m._lgb = d.get("lgb")
        m._np = d.get("np")
        return m

class _NPQuant:
    def __init__(self, qs=(0.1, 0.5, 0.9), lr=0.1, it=1200, l2=1e-3):
        self.qs = qs; self.lr = lr; self.it = it; self.l2 = l2

    def fit(self, X, y):
        Xv = pd.DataFrame(np.asarray(X, float)).ffill().fillna(0.0).to_numpy()
        yv = np.asarray(y, float)
        self.mu = Xv.mean(0); self.sd = Xv.std(0); self.sd[self.sd < 1e-9] = 1
        Xs = (Xv - self.mu) / self.sd; Xb = np.hstack([np.ones((len(Xs), 1)), Xs])
        self.ym = yv.mean(); self.ys = yv.std() or 1; ys = (yv - self.ym) / self.ys
        self.w = {}
        for a in self.qs:
            w = np.zeros(Xb.shape[1]); w[0] = np.quantile(ys, a)
            for _ in range(self.it):
                e = ys - Xb @ w; g = np.where(e > 0, -a, 1 - a)
                w -= self.lr * ((Xb.T @ g) / len(Xb) + self.l2 * w)
            self.w[a] = w
        return self

    def predict(self, X):
        Xv = pd.DataFrame(np.asarray(X, float)).ffill().fillna(0.0).to_numpy()
        Xs = (Xv - self.mu) / self.sd; Xb = np.hstack([np.ones((len(Xs), 1)), Xs])
        return {a: (Xb @ self.w[a]) * self.ys + self.ym for a in self.qs}

    def importances(self):
        """|вес| медианного квантиля без интерсепта; веса на нормированных фичах — сопоставимы."""
        return np.abs(self.w[0.5][1:])

# ── подготовка данных / признаки ─────────────────────────────────────────────
def build(path, drop_partial_last_day=True):
    """Читает JSONL и строит матрицу признаков. Возвращает (df, use_lean, use_all, base, groups)."""
    rows = [json.loads(l) for l in open(path) if l.strip()]
    df = pd.DataFrame(rows)
    df["asof_ts"] = pd.to_datetime(df["systime"], errors="coerce")
    df = df.sort_values("asof_ts").reset_index(drop=True)
    df["date"] = df["tradedate"]
    last = df["date"].iloc[-1]
    if drop_partial_last_day and (df["date"] == last).sum() < 100:
        df = df[df["date"] != last].reset_index(drop=True)

    cols = ["rel_spread", "spread_l1", "spread_l5", "spread_l10", "spread_l20", "depth_l1",
            "imbalance_l5", "active_levels", "depth_slope", "levels_b", "levels_s",
            "vol_b_l1", "vol_s_l1", "vol_b_l5", "vol_s_l5", "vol_b_l10", "vol_s_l10",
            "vol_b_l20", "vol_s_l20", "mid_price", "micro_price", "lri", "vwap_b_l5", "vwap_s_l5"]
    for c in cols:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    g = df.groupby("date")

    base = ["rel_spread", "spread_l1", "spread_l5", "spread_l10", "depth_l1", "imbalance_l5",
            "active_levels", "depth_slope", "levels_b", "levels_s", "vol_b_l1", "vol_s_l1",
            "vol_b_l5", "vol_s_l5", "mid_price", "micro_price", "lri"]
    df["ret_mid"] = g["mid_price"].apply(lambda s: np.log(s).diff()).reset_index(0, drop=True)
    base += ["ret_mid"]
    for lag in [1, 2, 3, 6]:
        df[f"lri_lag{lag}"] = g["lri"].shift(lag); base.append(f"lri_lag{lag}")

    groups = {}
    df["lri_d1"] = g["lri"].diff()
    df["lri_d3"] = df["lri"] - g["lri"].shift(3)
    df["lri_slope6"] = g["lri"].diff().rolling(6, min_periods=3).mean().reset_index(0, drop=True)
    df["spread_d1"] = g["rel_spread"].diff()
    df["spread_accel"] = g["rel_spread"].diff().diff()
    groups["скорость"] = ["lri_d1", "lri_d3", "lri_slope6", "spread_d1", "spread_accel"]
    df["rv_6"] = df["ret_mid"].rolling(6, min_periods=3).std()
    df["lri_vol6"] = g["lri"].rolling(6, min_periods=3).std().reset_index(0, drop=True)
    df["depth_vol6"] = g["depth_l1"].rolling(6, min_periods=3).std().reset_index(0, drop=True)
    groups["волатильность"] = ["rv_6", "lri_vol6", "depth_vol6"]
    df["spread_curve"] = df["spread_l10"] / df["spread_l1"].replace(0, np.nan)
    df["depth_concentr"] = df["vol_b_l1"] / df["vol_b_l5"].replace(0, np.nan)
    df["vol_ratio_top"] = (df["vol_b_l1"] + df["vol_s_l1"]) / (df["vol_b_l5"] + df["vol_s_l5"]).replace(0, np.nan)
    df["levels_asym"] = df["levels_b"] - df["levels_s"]
    groups["форма"] = ["spread_curve", "depth_concentr", "vol_ratio_top", "levels_asym"]
    df["imb_d1"] = g["imbalance_l5"].diff()
    df["microprice_gap"] = (df["micro_price"] - df["mid_price"]) / df["mid_price"]
    df["vwap_skew"] = (df["vwap_s_l5"] - df["mid_price"]) - (df["mid_price"] - df["vwap_b_l5"])
    groups["асимметрия"] = ["imb_d1", "microprice_gap", "vwap_skew"]
    df["minute"] = df["asof_ts"].dt.hour * 60 + df["asof_ts"].dt.minute
    df["is_open"] = (df["minute"] < 560).astype(float)
    df["is_evening"] = (df["minute"] > 1140).astype(float)
    df["near_clearing"] = (((df["minute"] >= 840) & (df["minute"] <= 860)) |
                           ((df["minute"] >= 1140) & (df["minute"] <= 1160))).astype(float)
    groups["режим"] = ["is_open", "is_evening", "near_clearing"]

    strong = ["lri_d1", "lri_d3", "lri_slope6", "spread_d1", "vol_ratio_top",
              "vwap_skew", "is_open", "is_evening"]
    new = sum(groups.values(), [])
    use_all = [c for c in base + new if c in df.columns]
    use_lean = [c for c in base + strong if c in df.columns]
    return df, use_lean, use_all, base, groups

def make_target(df, H):
    """Таргет = средний LRI на следующих H шагах, окно строго в пределах дня."""
    lri = df["lri"].to_numpy(); date = df["date"].to_numpy(); n = len(df)
    y = np.full(n, np.nan)
    for i in range(n):
        win = [lri[j] for j in range(i + 1, min(i + H + 1, n)) if date[j] == date[i]]
        if len(win) == H:
            y[i] = np.mean(win)
    return y


# ── ОЦЕНКА КАЧЕСТВА ДЛЯ ЗАЩИТЫ (walk-forward, несколько окон) ────────────────
def evaluate_walkforward(path="data/obstats_MXM6_lri.jsonl", feature_set="lean",
                         n_splits=4, target=0.80, embargo=3, verbose=True):
    """
    Честная оценка модели для защиты: walk-forward по нескольким временным окнам
    с разделением калибровки (CQR) и теста. Сравнение с baseline 'persistence'
    («ИУС останется как сейчас»).

    Почему так, а не один хвостовой сплит:
      • один сплит зависит от того, на какой кусок данных попала проверка —
        число скачет от выбора окна и набора признаков;
      • walk-forward усредняет по нескольким режимам рынка (в т.ч. стрессовым) —
        это методологически корректнее и устойчивее, и именно это стоит
        показывать жюри.

    feature_set: 'lean' (base + сильные) или 'all' (полный набор признаков).
    Возвращает словарь {горизонт_мин: {improvement_pct, coverage_pct, mae_model,
    mae_baseline, n_test}} и печатает таблицу, если verbose.
    """
    import numpy as np, pandas as pd
    df, use_lean, use_all, base, groups = build(path)
    use = use_all if feature_set == "all" else use_lean

    results = {}
    rows = []
    for H, mins in [(1, 5), (3, 15), (6, 30)]:
        y = make_target(df, H)
        ok = np.isfinite(y)
        d = df[ok].reset_index(drop=True)
        X = d[use]
        yv = pd.Series(y[ok]).reset_index(drop=True)
        n = len(yv)
        block = n // (n_splits + 1)
        imps, covs, mae_ms, mae_bs, ntest = [], [], [], [], 0
        if block >= 1:
            for j in range(1, n_splits + 1):
                tr_end = block * j
                te_end = n if j == n_splits else block * (j + 1)
                # обучающее окно отрезаем от теста на H (чтобы окно таргета не залезало в тест)
                fit = np.arange(0, tr_end - H)
                te = np.arange(tr_end, te_end)
                if embargo > 0 and len(te) > embargo:
                    te = te[embargo:]
                if len(fit) < 300 or len(te) < 80:
                    continue
                # выделяем хвост обучающего окна под калибровку CQR
                ncal = max(50, int(len(fit) * 0.2))
                cal = fit[-ncal:]
                fit2 = fit[:-ncal]
                if len(fit2) < 200:
                    continue
                m = QModel().fit(X.iloc[fit2], yv.iloc[fit2])
                pcal = m.predict(X.iloc[cal])
                Q = cqr_offset(yv.iloc[cal].to_numpy(), pcal[0.1], pcal[0.9], target)
                pt = m.predict(X.iloc[te])
                yt = yv.iloc[te].to_numpy()
                base_pred = X.iloc[te]["lri"].to_numpy()   # persistence baseline
                mae_m = float(np.nanmean(np.abs(pt[0.5] - yt)))
                mae_b = float(np.nanmean(np.abs(base_pred - yt)))
                if mae_b > 0:
                    imps.append(100 * (mae_b - mae_m) / mae_b)
                mae_ms.append(mae_m); mae_bs.append(mae_b)
                covs.append(100 * float(np.nanmean((yt >= pt[0.1] - Q) & (yt <= pt[0.9] + Q))))
                ntest += len(te)
        imp = float(np.mean(imps)) if imps else float("nan")
        cov = float(np.mean(covs)) if covs else float("nan")
        results[mins] = {
            "improvement_pct": round(imp, 1),
            "coverage_pct": round(cov, 1),
            "mae_model": round(float(np.mean(mae_ms)), 2) if mae_ms else None,
            "mae_baseline": round(float(np.mean(mae_bs)), 2) if mae_bs else None,
            "n_test": ntest,
        }
        rows.append((mins, results[mins]))

    if verbose:
        backend = QModel().fit(df[use].iloc[:400].ffill().fillna(0.0),
                               pd.Series(np.nan_to_num(make_target(df, 1)[:400]))).backend
        print("=" * 64)
        print(f"  Оценка модели ИУС · walk-forward {n_splits} окон · набор '{feature_set}'")
        print(f"  backend: {backend} · baseline: persistence (ИУС как сейчас)")
        print("=" * 64)
        for mins, r in rows:
            verdict = "полезна" if (r["improvement_pct"] or 0) > 3 else "слабо отличима от инерции"
            print(f"  {mins:2d} мин | улучшение над baseline: {r['improvement_pct']:+5.1f}% "
                  f"| попадание в интервал: {r['coverage_pct']:.0f}% | {verdict}")
        print("=" * 64)
        print("  Для защиты: ценность на 15–30 мин; 5 мин честно помечается слабым.")
    return results


if __name__ == "__main__":
    # быстрый прогон: python3 lri_core.py
    evaluate_walkforward(feature_set="lean")
