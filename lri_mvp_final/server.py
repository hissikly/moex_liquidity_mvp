"""
server.py — сервер дашборда ИУС/РСЛ (объединённая версия).

База: ядро из test (lri_core) — обучение квантильных моделей на 5/15/30 мин,
CQR-калибровка, проигрыш исторического JSONL как live-поток.

Добавлено из полной версии:
  • /api/hint — подсказка маркет-мейкеру от языковой модели (LLM).
      Ключ НИКОГДА не попадает в браузер: браузер зовёт только этот локальный
      эндпоинт, сам сервер ходит в OpenRouter. Есть сверщик (анти-галлюцинация)
      и шаблонный фолбэк, если ключа нет или модель недоступна.
  • уровень эскалации (0–3) и градуированность по уверенности — считаются на
      сервере и отдаются в /api/tick, чтобы интерфейс показывал лестницу РСЛ.

Запуск:  python server.py --data data/obstats_MXM6_lri.jsonl --port 5000
Открыть: http://localhost:5000/
"""
from __future__ import annotations
import argparse, os, threading, json, re, urllib.request, urllib.error
import numpy as np, pandas as pd
from flask import Flask, jsonify, send_from_directory, request

import lri_core as core

HORIZONS = [1, 3, 6]          # шаги = 5/15/30 мин
SHOCK_THRESHOLD = 40          # порог "обвала ликвидности" для вероятностей
TARGET_COV = 0.80
WARMUP = 60
FORCE_RETRAIN = False         # --retrain принудительно переобучает, игнорируя кэш

# ── пороги зон ИУС (едины с презентацией) ──
Z_FRAGILE = 35                # < 35 — хрупкий
Z_WATCH   = 50                # 35..50 — под наблюдением; >=50 — устойчивый
CI_WIDE   = 22                # ширина интервала, выше которой модель «не уверена»

# ── ключ языковой модели (из .env, НЕ из кода) ──
def _load_env():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(p):
        return
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
_load_env()

MODEL = "nvidia/nemotron-3-nano-30b-a3b:free"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = (
    "Ты — ассистент оператора рынка Московской Биржи. Тебе дают ГОТОВЫЙ факт-лист "
    "по маркет-мейкеру: все числа и драйверы уже посчитаны другой системой. "
    "Твоя единственная задача — перевести факт-лист в вежливую человекочитаемую "
    "подсказку для маркет-мейкера на русском языке. СТРОГИЕ ПРАВИЛА: "
    "(1) НЕ добавляй ни одного числа, которого нет во входе. "
    "(2) НЕ придумывай новых причин или драйверов. "
    "(3) Тон строго рекомендательный, без приказов: биржа не командует частным ММ. "
    "(4) Структура: что произойдёт (прогноз и диапазон) -> почему (драйверы) -> "
    "что это значит для адресата (его отклонение от обязательств) -> мягкая рекомендация. "
    "(5) Объём — 2-4 предложения, без воды, без англицизмов. "
    "Верни только текст подсказки, без преамбулы."
)

app = Flask(__name__, static_folder=None)

# Человекочитаемые названия признаков для вкладки «Объяснение» (вклад в прогноз).
# Только признаки, которые модель реально использует (см. lri_core.build).
FEATURE_RU = {
    "rel_spread": "Относительный спред", "spread_l1": "Спред L1", "spread_l5": "Спред L5",
    "spread_l10": "Спред L10", "depth_l1": "Глубина L1", "imbalance_l5": "Имбаланс L5",
    "active_levels": "Активные уровни", "depth_slope": "Наклон стакана",
    "levels_b": "Уровней bid", "levels_s": "Уровней ask",
    "vol_b_l1": "Объём bid L1", "vol_s_l1": "Объём ask L1",
    "vol_b_l5": "Объём bid L5", "vol_s_l5": "Объём ask L5",
    "mid_price": "Средняя цена", "micro_price": "Микроцена", "lri": "Текущий ИУС",
    "ret_mid": "Доходность цены",
    "lri_lag1": "ИУС лаг 1", "lri_lag2": "ИУС лаг 2", "lri_lag3": "ИУС лаг 3", "lri_lag6": "ИУС лаг 6",
    "lri_d1": "Скорость ИУС", "lri_d3": "ИУС за 3 шага", "lri_slope6": "Тренд ИУС",
    "spread_d1": "Изменение спреда", "vol_ratio_top": "Концентрация на L1",
    "vwap_skew": "Перекос VWAP", "is_open": "Открытие сессии", "is_evening": "Вечерняя сессия",
}

STATE = {
    "df": None, "use": None, "models": {}, "Q": {},
    "playhead": WARMUP, "ready": False, "lock": threading.Lock(),
    "importances": [],  # [{name, ru, weight}] — реальные важности модели на горизонте РСЛ
}

# ─────────────────────────  ОБУЧЕНИЕ  ─────────────────────────

def _data_fingerprint(data_path):
    """Отпечаток данных: размер + время изменения. Если данные сменились — кэш недействителен."""
    try:
        st = os.stat(data_path)
        return f"{st.st_size}_{int(st.st_mtime)}"
    except OSError:
        return "nofile"

def _cache_dir():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache")
    os.makedirs(d, exist_ok=True)
    return d

def _try_load_cache(data_path, use):
    """Вернуть (models, Q) из кэша, если он есть и соответствует текущим данным. Иначе None."""
    cdir = _cache_dir()
    meta_path = os.path.join(cdir, "meta.json")
    if not os.path.exists(meta_path):
        return None
    try:
        meta = json.load(open(meta_path, encoding="utf-8"))
    except Exception:
        return None
    if meta.get("fingerprint") != _data_fingerprint(data_path):
        print("[server] кэш модели устарел (данные изменились) — переобучаю")
        return None
    if sorted(meta.get("horizons", [])) != sorted(HORIZONS):
        return None
    models, Q = {}, {}
    for H in HORIZONS:
        mp = os.path.join(cdir, f"qmodel_h{H}.pkl")
        if not os.path.exists(mp):
            return None
        try:
            models[H] = core.QModel.load(mp)
        except Exception as e:
            print(f"[server] не удалось загрузить кэш H{H}: {e} — переобучаю")
            return None
        Q[H] = float(meta.get("Q", {}).get(str(H), 0.0))
    print(f"[server] загружена предобученная модель из кэша ({models[HORIZONS[0]].backend})")
    return models, Q

def _save_cache(data_path, models, Q):
    cdir = _cache_dir()
    for H, m in models.items():
        m.save(os.path.join(cdir, f"qmodel_h{H}.pkl"))
    meta = {"fingerprint": _data_fingerprint(data_path),
            "horizons": HORIZONS,
            "backend": models[HORIZONS[0]].backend,
            "Q": {str(H): float(Q.get(H, 0.0)) for H in HORIZONS}}
    json.dump(meta, open(os.path.join(cdir, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[server] модель сохранена в кэш: {cdir}")

def train_all(data_path):
    print(f"[server] читаю данные: {data_path}")
    df, use_lean, use_all, base, groups = core.build(data_path)
    use = use_lean
    print(f"[server] {len(df)} строк, {df['date'].nunique()} дней, {len(use)} признаков")

    # 1) пробуем взять готовую модель с диска (если данные не менялись)
    cached = None if FORCE_RETRAIN else _try_load_cache(data_path, use)
    if cached is not None:
        STATE["models"], STATE["Q"] = cached
    else:
        # 2) обучаем заново и сохраняем в кэш
        for H in HORIZONS:
            y = core.make_target(df, H)
            ok = np.isfinite(y)
            d = df[ok].reset_index(drop=True)
            X = d[use]; yv = pd.Series(y[ok])
            n = len(yv)
            n_cal = max(50, int(n * 0.2))
            fit_idx = np.arange(0, max(0, n - n_cal - H))
            cal_idx = np.arange(n - n_cal, n)
            if len(fit_idx) < max(150, H + 20):
                fit_idx = np.arange(0, n); cal_idx = np.array([], dtype=int)
            m = core.QModel().fit(X.iloc[fit_idx], yv.iloc[fit_idx])
            Q = 0.0
            if len(cal_idx) > 0:
                pc = m.predict(X.iloc[cal_idx])
                Q = core.cqr_offset(yv.iloc[cal_idx].to_numpy(), pc[0.1], pc[0.9], target=TARGET_COV)
            STATE["models"][H] = m
            STATE["Q"][H] = Q
            print(f"[server] горизонт {H*5} мин: backend={m.backend}, fit={len(fit_idx)}, "
                  f"cal={len(cal_idx)}, CQR Q={Q:+.2f}")
        try:
            _save_cache(data_path, STATE["models"], STATE["Q"])
        except Exception as e:
            print(f"[server] не удалось сохранить кэш: {e}")

    STATE["df"] = df
    STATE["use"] = use
    STATE["importances"] = _feature_importances(STATE["models"].get(6), use, df=df)
    STATE["ready"] = True
    _k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if _k:
        print(f"[server] LLM-подсказки: ВКЛ · модель {MODEL} · ключ найден (…{_k[-4:]})")
    else:
        print("[server] LLM-подсказки: ВЫКЛ · ключ OPENROUTER_API_KEY не найден в .env → будет шаблон")
    print("[server] модели готовы. Открой http://localhost:5000/")

def _feature_importances(model, use, top=6, df=None):
    """Реальные важности признаков из обученной модели прогноза ИУС.
    LightGBM → усреднённый gain по трём квантилям; numpy-фолбэк → |нормированные веса|.
    Знак влияния: numpy → знак веса; LightGBM → знак корреляции признака с ИУС.
    Возвращает топ-N как [{name, ru, weight, sign}], weight в долях (сумма модулей = 1)."""
    if model is None or not use:
        return []
    imp = None; signs = None
    if getattr(model, "_lgb", None) is not None:
        mats = []
        for q in (0.1, 0.5, 0.9):
            try:
                mats.append(np.asarray(model._lgb[q].feature_importances_, float))
            except Exception:
                pass
        if mats:
            imp = np.mean(mats, axis=0)
        # знак влияния приближаем корреляцией признака с текущим ИУС
        if df is not None and "lri" in df.columns:
            try:
                sg = []
                for nm in use:
                    if nm in df.columns:
                        c = np.corrcoef(df[nm].fillna(0.0), df["lri"].fillna(0.0))[0, 1]
                        sg.append(0.0 if not np.isfinite(c) else c)
                    else:
                        sg.append(0.0)
                signs = np.sign(np.asarray(sg))
            except Exception:
                signs = None
    if imp is None and getattr(model, "_np", None) is not None:
        w = {a: model._np.w[a][1:] for a in model._np.qs}  # без свободного члена
        wm = w[0.5]
        imp = np.abs(wm); signs = np.sign(wm)
    if imp is None or imp.sum() <= 0:
        return []
    imp = imp / imp.sum()
    order = np.argsort(imp)[::-1][:top]
    out = []
    for k in order:
        nm = use[k]
        sg = float(signs[k]) if signs is not None else 0.0
        out.append({"name": nm, "ru": FEATURE_RU.get(nm, nm),
                    "weight": round(float(imp[k]), 4), "sign": sg})
    return out

def _erf(x):
    t = 1.0 / (1.0 + 0.3275911 * abs(x))
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return float(np.sign(x) * y)

def _predict_row(i):
    df = STATE["df"]; use = STATE["use"]
    Xrow = df[use].iloc[[i]]
    out = {}
    for H in HORIZONS:
        m = STATE["models"][H]; Q = STATE["Q"][H]
        pq = m.predict(Xrow)
        p10 = float(pq[0.1][0]) - Q
        p50 = float(pq[0.5][0])
        p90 = float(pq[0.9][0]) + Q
        p10, p90 = max(0.0, min(p10, p90)), min(100.0, max(p10, p90))
        sigma = max(1e-6, (p90 - p10) / 2.563)
        z = (SHOCK_THRESHOLD - p50) / sigma
        prob_shock = float(0.5 * (1 + _erf(z / np.sqrt(2))))
        out[H] = {"p10": round(p10, 1), "p50": round(p50, 1), "p90": round(p90, 1),
                  "prob_shock": round(100 * prob_shock, 0)}
    return out

def _level(lri_now, preds):
    """Уровень эскалации РСЛ 0–3 с градуировкой по уверенности.
    На широком (неуверенном) интервале сильные уровни запрещены."""
    h30 = preds[6]
    p50 = h30["p50"]; width = h30["p90"] - h30["p10"]; p_shock = h30["prob_shock"]
    uncertain = width > CI_WIDE
    # базовый уровень по тяжести прогноза
    if p50 >= Z_WATCH and lri_now >= Z_WATCH:
        lvl = 0                                  # норма
    elif p50 >= Z_FRAGILE and not (lri_now < Z_FRAGILE):
        lvl = 1                                  # раннее предупреждение
    elif p_shock >= 70 and p50 < Z_FRAGILE:
        lvl = 3                                  # критический
    else:
        lvl = 2                                  # активное спасение
    # предохранитель: модель не уверена → не выше уровня 1
    if uncertain and lvl >= 2:
        lvl = 1
    names = {0: "норма", 1: "раннее предупреждение",
             2: "активное спасение", 3: "критический"}
    return {"level": lvl, "level_name": names[lvl], "uncertain": uncertain,
            "ci_width": round(width, 1)}

def _book_from_row(row):
    mid = float(row.get("mid_price", 100000) or 100000)
    spread_ticks = float(row.get("spread_l1", 8) or 8)
    tick = 10
    half = max(1, spread_ticks) * tick / 2
    bid0 = mid - half; ask0 = mid + half
    def fill(top, l5):
        top = float(top or 100); l5 = float(l5 or top * 4)
        per = max(10.0, (l5 - top) / 4.0)
        return [int(top + per * k) for k in range(8)]
    bidv = fill(row.get("vol_b_l1"), row.get("vol_b_l5"))
    askv = fill(row.get("vol_s_l1"), row.get("vol_s_l5"))
    bids = [{"price": int(bid0 - k * tick), "qty": bidv[k]} for k in range(8)]
    asks = [{"price": int(ask0 + k * tick), "qty": askv[k]} for k in range(8)]
    return {"bid": bids, "ask": asks, "spread_ticks": round(spread_ticks, 1)}

# ─────────────────────────  LLM-ПОДСКАЗКА  ─────────────────────────

def build_factsheet(d):
    drivers = d.get("drivers", [])[:3]
    drv = ", ".join(x.get("name", "") for x in drivers) or "расширение спреда, уход глубины"
    return {
        "мм": d.get("mm", "MM_07"),
        "инструмент": d.get("ticker", "MXM6"),
        "горизонт_мин": d.get("hz", 30),
        "lri_now": d.get("lri_now"),
        "lri_pred": d.get("q50"),
        "ci": [d.get("q10"), d.get("q90")],
        "p_obval": d.get("p_critical"),
        "драйверы": drv,
        "уровень": d.get("level_name", "активное спасение"),
        "_level": d.get("level", 2),
    }

def allowed_numbers(fs):
    nums = set()
    for v in [fs["lri_now"], fs["lri_pred"], fs["горизонт_мин"],
              fs["ci"][0], fs["ci"][1]]:
        if v is None: continue
        nums.add(str(int(round(float(v))))); nums.add(str(round(float(v), 1)))
    if fs["p_obval"] is not None:
        nums.add(str(int(round(float(fs["p_obval"]) * 100))))
    return nums

def verifier(text, fs):
    allowed = allowed_numbers(fs); fs_str = str(fs)
    everyday = {str(x) for x in range(0, 11)} | {str(x) for x in (15, 20, 30, 45, 60)}
    for f in re.findall(r"\d+(?:[.,]\d+)?", text):
        norm = f.replace(",", "."); base = norm.split(".")[0]
        if norm in allowed or base in allowed or base in fs_str or norm in fs_str:
            continue
        if base in everyday:
            continue
        return False, f
    return True, None

def template_hint(fs):
    drv = fs["драйверы"]
    if fs.get("_level", 2) <= 1:
        return (f"Раннее предупреждение по {fs['инструмент']}: прогноз ИУС на {fs['горизонт_мин']} мин — "
                f"ориентир {fs['lri_pred']} (диапазон {fs['ci'][0]}–{fs['ci'][1]}). Наметилось ухудшение, "
                f"стакан пока в порядке. Факторы — {drv}. Просим дежурных ММ удержать котировки.")
    return (f"По {fs['инструмент']} прогнозируется истончение стакана в ~{fs['горизонт_мин']} мин "
            f"(ориентир {fs['lri_pred']}, диапазон {fs['ci'][0]}–{fs['ci'][1]}). "
            f"Факторы — {drv}. Рекомендуем восстановить глубину бида.")

def call_openrouter(fs, api_key):
    lvl = fs.get("_level", 2)
    tone = ("Это УРОВЕНЬ 1 (раннее предупреждение): стакан ещё цел, тон — мягкое уведомление."
            if lvl <= 1 else
            "Это УРОВЕНЬ активного спасения: адресная рекомендация ММ с упоминанием отклонения от обязательств.")
    fs_clean = {k: v for k, v in fs.items() if k != "_level"}
    user_msg = (tone + "\n\nФакт-лист (числа уже посчитаны, не меняй):\n"
                + json.dumps(fs_clean, ensure_ascii=False, indent=2)
                + "\n\nВыдай ТОЛЬКО текст подсказки на русском (2-4 предложения). "
                  "Без рассуждений, без заголовков.")
    payload = {"model": MODEL, "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg}],
        "max_tokens": 1200, "temperature": 0.3,
        "reasoning": {"enabled": False}}
    req = urllib.request.Request(
        OPENROUTER_URL, data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json",
                 "HTTP-Referer": "http://localhost",
                 "X-Title": "MOEX LRI RSL MVP"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    return _extract_text(data)


def _extract_text(data):
    """Достаёт текст из ответа OpenRouter, включая reasoning-модели."""
    try:
        choice = data["choices"][0]
    except (KeyError, IndexError, TypeError):
        return ""
    msg = choice.get("message") or {}
    c = msg.get("content")
    if isinstance(c, str) and c.strip():
        return c.strip()
    if isinstance(c, list):
        parts = []
        for blk in c:
            if isinstance(blk, dict):
                t = blk.get("text") or blk.get("content")
                if isinstance(t, str):
                    parts.append(t)
            elif isinstance(blk, str):
                parts.append(blk)
        if "".join(parts).strip():
            return "".join(parts).strip()
    for key in ("reasoning", "reasoning_content"):
        rr = msg.get(key)
        if isinstance(rr, str) and rr.strip():
            return rr.strip()
    t = choice.get("text")
    if isinstance(t, str) and t.strip():
        return t.strip()
    return ""

# ─────────────────────────  МАРШРУТЫ  ─────────────────────────

@app.route("/")
def index():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), "mvp.html")

@app.route("/<path:fname>")
def static_file(fname):
    # Отдаём статику (например MOEX_logo.png) из папки приложения. Логотип также
    # встроен в mvp.html как base64, так что интерфейс не зависит от этого маршрута.
    if fname.startswith("api/"):
        return jsonify({"error": "not found"}), 404
    root = os.path.dirname(os.path.abspath(__file__))
    if os.path.isfile(os.path.join(root, fname)):
        return send_from_directory(root, fname)
    return jsonify({"error": "not found"}), 404

@app.route("/api/status")
def status():
    return jsonify({"ready": STATE["ready"],
                    "n": 0 if STATE["df"] is None else len(STATE["df"]),
                    "playhead": STATE["playhead"],
                    "horizons_min": [h * 5 for h in HORIZONS],
                    "llm": bool(os.environ.get("OPENROUTER_API_KEY"))})

@app.route("/api/tick")
def tick():
    if not STATE["ready"]:
        return jsonify({"ready": False}), 503
    with STATE["lock"]:
        df = STATE["df"]; n = len(df); i = STATE["playhead"]
        if i >= n - max(HORIZONS):
            STATE["playhead"] = WARMUP; i = WARMUP
        STATE["playhead"] = i + 1
    row = df.iloc[i].to_dict()
    preds = _predict_row(i)
    lri_now = round(float(row.get("lri", 50) or 50), 1)
    esc = _level(lri_now, preds)
    return jsonify({
        "ready": True, "index": int(i), "ts": str(row.get("systime", "")),
        "lri": lri_now,
        "forecast": {str(H * 5): preds[H] for H in HORIZONS},
        "escalation": esc,
        "importances": STATE.get("importances", []),
        "book": _book_from_row(row),
        "stats": {
            "spread_ticks": round(float(row.get("spread_l1", 0) or 0), 1),
            "rel_spread": round(float(row.get("rel_spread", 0) or 0), 4),
            "imbalance": round(float(row.get("imbalance_l5", 0) or 0), 3),
            "depth_l1": round(float(row.get("depth_l1", 0) or 0), 1),
            "active_levels": int(row.get("active_levels", 0) or 0),
        },
    })

@app.route("/api/hint", methods=["POST"])
def hint():
    """Подсказка ММ: числа уже посчитаны до LLM, LLM только формулирует."""
    d = request.get_json(force=True, silent=True) or {}
    fs = build_factsheet(d)
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    result = {"factsheet": {k: v for k, v in fs.items() if k != "_level"}}
    if not api_key:
        result["hint"] = template_hint(fs)
        result["source"] = "template"
        result["note"] = "Ключ языковой модели не задан (.env) — выдан шаблон. Это безопасно."
        return jsonify(result)
    try:
        text = call_openrouter(fs, api_key)
        ok, bad = verifier(text, fs)
        if ok and text:
            result["hint"] = text; result["source"] = "llm"
        else:
            result["hint"] = template_hint(fs); result["source"] = "template"
            result["llm_raw"] = text[:500]
            result["note"] = (f"Сверщик заблокировал постороннее число «{bad}» — выдан шаблон."
                              if bad else "Пустой ответ модели — выдан шаблон.")
    except Exception as e:
        result["hint"] = template_hint(fs); result["source"] = "template"
        result["llm_error"] = str(e)[:200]
        result["note"] = "Языковая модель недоступна — выдан шаблон."
    return jsonify(result)

def main():
    global FORCE_RETRAIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/obstats_MXM6_lri.jsonl")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--retrain", action="store_true",
                    help="переобучить модель заново, игнорируя сохранённый кэш")
    args = ap.parse_args()
    FORCE_RETRAIN = args.retrain
    threading.Thread(target=train_all, args=(args.data,), daemon=True).start()
    app.run(host=args.host, port=args.port, threaded=True)

if __name__ == "__main__":
    main()
