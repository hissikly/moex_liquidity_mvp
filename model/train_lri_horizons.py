"""
train_horizons.py — обучение LRI-модели и сравнение метрик на горизонтах 5/15/30 мин.

Что делает:
  • из L2-файла строит признаки стакана (point-in-time, без утечек);
  • для каждого горизонта (1/3/6 шагов = 5/15/30 мин) строит таргет = будущий
    средний LRI; окно строго в пределах торгового дня (не через ночь/клиринг);
  • честная проверка: walk-forward по времени + purge/embargo на границе;
  • рядом с моделью — baseline persistence ("оставить как есть") и медиана;
  • КАЛИБРОВКА интервалов через Conformalized Quantile Regression (CQR):
    хвост train-части каждого фолда выделяется под калибровку (по времени,
    между train и test), интервал [q10,q90] расширяется/сужается до целевого
    покрытия (по умолчанию 0.80). Выводится покрытие ДО и ПОСЛЕ калибровки;
  • метрики: MAE, RMSE, R2, skill vs persistence, pinball, покрытие.
  • подробное логирование каждого фолда и каждого горизонта.
Нужны только pandas + numpy. LightGBM подхватывается автоматически, если есть.

Запуск:  python train_horizons.py --data obstats_MXM6_lri.jsonl
"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd

# ── метрики ──────────────────────────────────────────────────────────────────
def mae(a,b): return float(np.mean(np.abs(np.asarray(a,float)-np.asarray(b,float))))
def rmse(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float); return float(np.sqrt(np.mean((a-b)**2)))
def pinball(y,q,a):
    y,q=np.asarray(y,float),np.asarray(q,float); e=y-q
    return float(np.mean(np.maximum(a*e,(a-1)*e)))
def coverage(y,lo,hi):
    y,lo,hi=np.asarray(y,float),np.asarray(lo,float),np.asarray(hi,float)
    return float(np.mean((y>=lo)&(y<=hi))) if len(y) else float("nan")
def r2(y,pred):
    """Классический R^2: 1 - SS_res/SS_tot (база сравнения = среднее)."""
    y,pred=np.asarray(y,float),np.asarray(pred,float)
    ss_res=np.sum((y-pred)**2); ss_tot=np.sum((y-np.mean(y))**2)
    return float(1-ss_res/ss_tot) if ss_tot>0 else float("nan")

def perm_importance(model, X, y, feat_cols, rng, n_repeat=2):
    """
    Permutation importance: насколько РАСТЁТ MAE медианного прогноза, если
    значения признака перемешать. Честно и одинаково для LightGBM и numpy:
    важность = (MAE с перемешанным признаком) - (MAE без перемешивания).
    Считается на ТЕСТЕ (out-of-sample). Возвращает dict feat -> прирост MAE.
    """
    base=mae(model.predict(X)[0.5], y)
    imp={}
    Xv=X.reset_index(drop=True)
    for c in feat_cols:
        inc=[]
        for _ in range(n_repeat):
            Xp=Xv.copy()
            Xp[c]=Xp[c].sample(frac=1.0, random_state=rng.integers(1e9)).to_numpy()
            inc.append(mae(model.predict(Xp)[0.5], y)-base)
        imp[c]=float(np.mean(inc))
    return imp

def cqr_offset(y_cal, lo_cal, hi_cal, target=0.80):
    """
    Conformalized Quantile Regression: по калибровочному набору вычисляем,
    на сколько раздвинуть/сжать интервал [lo,hi], чтобы фактическое покрытие
    совпало с целевым `target`. Гарантия маржинального покрытия >= target.
      conformity score: E_i = max(lo - y, y - hi)  (отрицателен, если y внутри)
      Q = эмпирический квантиль уровня ceil((n+1)*target)/n от E
      калиброванный интервал: [lo - Q, hi + Q]
    """
    y=np.asarray(y_cal,float); lo=np.asarray(lo_cal,float); hi=np.asarray(hi_cal,float)
    E=np.maximum(lo-y, y-hi)
    n=len(E)
    if n<2: return 0.0
    k=min(n, int(np.ceil((n+1)*target)))           # ранг квантиля с поправкой
    Q=np.sort(E)[k-1]                               # k-я по порядку ошибка
    return float(Q)

# ── purged walk-forward ──────────────────────────────────────────────────────
def walk_forward(n, n_splits, horizon, embargo, min_train, min_test):
    block=n//(n_splits+1)
    if block<1: return
    for j in range(1,n_splits+1):
        tr_end=block*j; te_start=tr_end
        te_end=n if j==n_splits else block*(j+1)
        tr=np.arange(0,tr_end); te=np.arange(te_start,min(te_end,n))
        tr=tr[(tr+horizon)<te_start]                       # PURGE: метка не лезет в тест
        if embargo>0 and len(te)>embargo: te=te[embargo:]  # EMBARGO: лаги не лезут в train
        if len(tr)>=min_train and len(te)>=min_test:
            yield tr,te

# ── квантильная модель: LightGBM или numpy-фолбэк ────────────────────────────
class QModel:
    def __init__(self): self.backend="?"; self._lgb=None; self._np=None
    def fit(self,X,y):
        try:
            import lightgbm as lgb
            Xf=X.ffill().fillna(0.0); self._lgb={}
            for q in (0.1,0.5,0.9):
                m=lgb.LGBMRegressor(objective="quantile",alpha=q,n_estimators=400,
                    num_leaves=31,learning_rate=0.05,min_child_samples=40,verbose=-1)
                m.fit(Xf,y); self._lgb[q]=m
            self.backend="LightGBM"
        except ImportError:
            self._np=_NPQuant().fit(X,y); self.backend="numpy-fallback"
        return self
    def predict(self,X):
        if self._lgb is not None:
            Xf=X.ffill().fillna(0.0)
            raw=np.vstack([self._lgb[q].predict(Xf) for q in (0.1,0.5,0.9)]).T
        else:
            d=self._np.predict(X); raw=np.vstack([d[0.1],d[0.5],d[0.9]]).T
        s=np.sort(raw,axis=1)                              # монотонизация квантилей
        return {0.1:s[:,0],0.5:s[:,1],0.9:s[:,2]}

class _NPQuant:
    def __init__(self,qs=(0.1,0.5,0.9),lr=0.1,it=1200,l2=1e-3):
        self.qs=qs; self.lr=lr; self.it=it; self.l2=l2
    def fit(self,X,y):
        Xv=pd.DataFrame(np.asarray(X,float)).ffill().fillna(0.0).to_numpy()
        yv=np.asarray(y,float)
        self.mu=Xv.mean(0); self.sd=Xv.std(0); self.sd[self.sd<1e-9]=1
        Xs=(Xv-self.mu)/self.sd; Xb=np.hstack([np.ones((len(Xs),1)),Xs])
        self.ym=yv.mean(); self.ys=yv.std() or 1; ys=(yv-self.ym)/self.ys
        self.w={}
        for a in self.qs:
            w=np.zeros(Xb.shape[1]); w[0]=np.quantile(ys,a)
            for _ in range(self.it):
                e=ys-Xb@w; g=np.where(e>0,-a,1-a)
                w-=self.lr*((Xb.T@g)/len(Xb)+self.l2*w)
            self.w[a]=w
        return self
    def predict(self,X):
        Xv=pd.DataFrame(np.asarray(X,float)).ffill().fillna(0.0).to_numpy()
        Xs=(Xv-self.mu)/self.sd; Xb=np.hstack([np.ones((len(Xs),1)),Xs])
        return {a:(Xb@self.w[a])*self.ys+self.ym for a in self.qs}

# ── подготовка данных ────────────────────────────────────────────────────────
def build(path, verbose=False):
    rows=[json.loads(l) for l in open(path) if l.strip()]
    df=pd.DataFrame(rows)
    df["asof_ts"]=pd.to_datetime(df["systime"],errors="coerce")
    df=df.sort_values("asof_ts").reset_index(drop=True)
    df["date"]=df["tradedate"]
    last=df["date"].iloc[-1]
    if (df["date"]==last).sum()<100: df=df[df["date"]!=last].reset_index(drop=True)

    cols=["rel_spread","spread_l1","spread_l5","spread_l10","spread_l20","depth_l1",
          "imbalance_l5","active_levels","depth_slope","levels_b","levels_s",
          "vol_b_l1","vol_s_l1","vol_b_l5","vol_s_l5","vol_b_l10","vol_s_l10",
          "vol_b_l20","vol_s_l20","mid_price","micro_price","lri","vwap_b_l5","vwap_s_l5"]
    for c in cols:
        if c in df: df[c]=pd.to_numeric(df[c],errors="coerce")
    g=df.groupby("date")

    # БАЗОВЫЕ признаки стакана (моментальный срез)
    base=["rel_spread","spread_l1","spread_l5","spread_l10","depth_l1","imbalance_l5",
          "active_levels","depth_slope","levels_b","levels_s","vol_b_l1","vol_s_l1",
          "vol_b_l5","vol_s_l5","mid_price","micro_price","lri"]
    df["ret_mid"]=g["mid_price"].apply(lambda s:np.log(s).diff()).reset_index(0,drop=True)
    base+=["ret_mid"]
    for lag in [1,2,3,6]:
        df[f"lri_lag{lag}"]=g["lri"].shift(lag); base.append(f"lri_lag{lag}")

    # НОВЫЕ признаки (все причинные, в пределах дня). groups -> для отчёта.
    groups={}
    # скорость/ускорение ухудшения
    df["lri_d1"]=g["lri"].diff()
    df["lri_d3"]=df["lri"]-g["lri"].shift(3)
    df["lri_slope6"]=g["lri"].diff().rolling(6,min_periods=3).mean().reset_index(0,drop=True)
    df["spread_d1"]=g["rel_spread"].diff()
    df["spread_accel"]=g["rel_spread"].diff().diff()
    groups["скорость"]=["lri_d1","lri_d3","lri_slope6","spread_d1","spread_accel"]
    # волатильность/нестабильность
    df["rv_6"]=df["ret_mid"].rolling(6,min_periods=3).std()
    df["lri_vol6"]=g["lri"].rolling(6,min_periods=3).std().reset_index(0,drop=True)
    df["depth_vol6"]=g["depth_l1"].rolling(6,min_periods=3).std().reset_index(0,drop=True)
    groups["волатильность"]=["rv_6","lri_vol6","depth_vol6"]
    # форма стакана (хрупкость)
    df["spread_curve"]=df["spread_l10"]/df["spread_l1"].replace(0,np.nan)
    df["depth_concentr"]=df["vol_b_l1"]/df["vol_b_l5"].replace(0,np.nan)
    df["vol_ratio_top"]=(df["vol_b_l1"]+df["vol_s_l1"])/(df["vol_b_l5"]+df["vol_s_l5"]).replace(0,np.nan)
    df["levels_asym"]=df["levels_b"]-df["levels_s"]
    groups["форма"]=["spread_curve","depth_concentr","vol_ratio_top","levels_asym"]
    # асимметрия давления
    df["imb_d1"]=g["imbalance_l5"].diff()
    df["microprice_gap"]=(df["micro_price"]-df["mid_price"])/df["mid_price"]
    df["vwap_skew"]=(df["vwap_s_l5"]-df["mid_price"])-(df["mid_price"]-df["vwap_b_l5"])
    groups["асимметрия"]=["imb_d1","microprice_gap","vwap_skew"]
    # режим/время суток
    df["minute"]=df["asof_ts"].dt.hour*60+df["asof_ts"].dt.minute
    df["is_open"]=(df["minute"]<560).astype(float)
    df["is_evening"]=(df["minute"]>1140).astype(float)
    df["near_clearing"]=(((df["minute"]>=840)&(df["minute"]<=860))|((df["minute"]>=1140)&(df["minute"]<=1160))).astype(float)
    groups["режим"]=["is_open","is_evening","near_clearing"]

    # отобранные по важности (на обучающих фолдах) "сильные" новые признаки
    strong=["lri_d1","lri_d3","lri_slope6","spread_d1","vol_ratio_top",
            "vwap_skew","is_open","is_evening"]
    new=sum(groups.values(),[])
    use_all=[c for c in base+new if c in df.columns]
    use_lean=[c for c in base+strong if c in df.columns]
    use=(use_lean, use_all)
    return df, use, base, groups

def make_target(df, H):
    lri=df["lri"].to_numpy(); date=df["date"].to_numpy(); n=len(df)
    y=np.full(n,np.nan)
    for i in range(n):
        win=[lri[j] for j in range(i+1,min(i+H+1,n)) if date[j]==date[i]]
        if len(win)==H: y[i]=np.mean(win)
    return y

# ── один горизонт ────────────────────────────────────────────────────────────
def run_h(df, use, H, n_splits=4, target_cov=0.80, cal_frac=0.2, log=print,
          collect_imp=False, rng=None):
    y=make_target(df,H)
    ok=np.isfinite(y)
    d=df[ok].reset_index(drop=True); X=d[use]; yv=pd.Series(y[ok])
    lri_now=d["lri"].astype(float).reset_index(drop=True)
    n=len(yv)
    log(f"\n{'#'*70}")
    log(f"# ГОРИЗОНТ {H*5} мин (H={H} шагов)")
    log(f"# размечено строк: {n} из {len(df)} ({n/len(df)*100:.1f}%)  |  целевое покрытие={target_cov:.0%}")
    log(f"{'#'*70}")
    M=[];Md=[];Pe=[];Pb=[];Cov0=[];Cov1=[];R2m=[];R2p=[];Wid0=[];Wid1=[];Bk="?";Qs=[]
    imp_acc={}
    if rng is None: rng=np.random.default_rng(0)
    fold_id=0
    for tr_full,te in walk_forward(n,n_splits,H,H,max(200,H+20),max(100,H)):
        # КАЛИБРОВКА: отрезаем ХВОСТ train (по времени, перед тестом) под CQR.
        # Между train_fit и калибровкой ставим зазор H (purge), чтобы метки не пересекались.
        n_cal=max(50,int(len(tr_full)*cal_frac))
        cal=tr_full[-n_cal:]
        fit=tr_full[:max(0,len(tr_full)-n_cal-H)]          # purge зазор H
        if len(fit)<max(150,H+20):                          # мало данных — без калибровки
            fit=tr_full; cal=np.array([],dtype=int)
        m=QModel().fit(X.iloc[fit],yv.iloc[fit]); Bk=m.backend

        # калибровочная поправка Q
        Q=0.0
        if len(cal)>0:
            pc=m.predict(X.iloc[cal])
            Q=cqr_offset(yv.iloc[cal].to_numpy(), pc[0.1], pc[0.9], target=target_cov)
        Qs.append(Q)

        pq=m.predict(X.iloc[te]); pred=pq[0.5]; yt=yv.iloc[te].to_numpy()
        lo0,hi0=pq[0.1],pq[0.9]                              # интервал ДО калибровки
        lo1,hi1=lo0-Q,hi0+Q                                 # интервал ПОСЛЕ калибровки
        med=np.full_like(yt,float(np.median(yv.iloc[fit] if len(fit) else yv.iloc[tr_full])))
        per=lri_now.iloc[te].to_numpy()

        c0=coverage(yt,lo0,hi0); c1=coverage(yt,lo1,hi1)
        w0=float(np.mean(hi0-lo0)); w1=float(np.mean(hi1-lo1))
        mae_m=mae(pred,yt)
        M.append(mae_m); Md.append(mae(med,yt)); Pe.append(mae(per,yt))
        Pb.append(np.mean([pinball(yt,pq[a],a) for a in (0.1,0.5,0.9)]))
        Cov0.append(c0); Cov1.append(c1); Wid0.append(w0); Wid1.append(w1)
        R2m.append(r2(yt,pred)); R2p.append(r2(yt,per))
        if collect_imp:
            fi=perm_importance(m, X.iloc[te], yt, use, rng)
            for k_,v_ in fi.items(): imp_acc[k_]=imp_acc.get(k_,0.0)+v_
        log(f"  фолд {fold_id}: fit={len(fit):5d} cal={len(cal):4d} test={len(te):5d} | "
            f"MAE={mae_m:5.2f} (persist={Pe[-1]:5.2f}) | "
            f"покрытие {c0:.0%}->{c1:.0%} | ширина CI {w0:5.1f}->{w1:5.1f} | Q={Q:+.2f}")
        fold_id+=1

    mm,pe,md=np.mean(M),np.mean(Pe),np.mean(Md)
    r2_model,r2_persist=np.mean(R2m),np.mean(R2p)
    cov0,cov1=np.mean(Cov0),np.mean(Cov1)
    log(f"  --- итог по горизонту {H*5} мин ---")
    log(f"  MAE модель={mm:.2f}  persistence={pe:.2f}  медиана={md:.2f}")
    log(f"  R2 модель={r2_model:.3f}  persistence={r2_persist:.3f}")
    log(f"  покрытие: до калибровки={cov0:.0%}  ПОСЛЕ CQR={cov1:.0%}  (цель {target_cov:.0%})")
    log(f"  средняя поправка Q={np.mean(Qs):+.2f}  ширина CI {np.mean(Wid0):.1f}->{np.mean(Wid1):.1f}")
    return {"горизонт":f"{H*5} мин","n":n,"backend":Bk,
            "MAE_модель":round(mm,2),"MAE_persistence":round(pe,2),"MAE_медиана":round(md,2),
            "R2_модель":round(r2_model,3),"R2_persistence":round(r2_persist,3),
            "skill_vs_persist":round(1-mm/pe,3),
            "улучш_над_persist_%":round((pe-mm)/pe*100,1),
            "pinball":round(np.mean(Pb),2),
            "покрытие_до":round(cov0,2),"покрытие_CQR":round(cov1,2),
            "вердикт":("полезна" if mm<min(pe,md) else "не бьёт baseline"),
            "_imp":{k_:v_/max(1,fold_id) for k_,v_ in imp_acc.items()}}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="obstats_MXM6_lri.jsonl")
    ap.add_argument("--cv",type=int,default=4)
    ap.add_argument("--target-cov",type=float,default=0.80,
                    help="целевое покрытие интервала [q10,q90] (0.80 по умолч.)")
    ap.add_argument("--cal-frac",type=float,default=0.2,
                    help="доля train под калибровочный набор CQR")
    ap.add_argument("--log",default=None,help="путь к файлу лога (помимо консоли)")
    ap.add_argument("--all-features",action="store_true",
                    help="использовать все 18 новых признаков (по умолч. только отобранные)")
    args=ap.parse_args()

    # логгер: пишет и в консоль, и в файл (если задан)
    logfile=open(args.log,"w",encoding="utf-8") if args.log else None
    def log(*a):
        line=" ".join(str(x) for x in a); print(line)
        if logfile: logfile.write(line+"\n"); logfile.flush()

    log("="*70)
    log("LRI — обучение по горизонтам 5/15/30 мин + CQR-калибровка интервалов")
    log("="*70)
    df,use_pair,base,groups=build(args.data, verbose=False)
    use = use_pair[0] if not args.all_features else use_pair[1]
    mode = "lean (отобранные)" if not args.all_features else "all (все 18 новых)"
    log(f"данные: {len(df)} строк, {df['date'].nunique()} дней, {len(use)} признаков [{mode}]")
    log(f"  базовых (срез стакана): {len(base)}; новых отобранных: {len(use)-len(base)}")
    log(f"  набор признаков: {', '.join(c for c in use if c not in base)}  (+ базовые)")
    log(f"целевое покрытие={args.target_cov:.0%}  |  доля калибровки={args.cal_frac:.0%}  |  фолдов={args.cv}")

    rng=np.random.default_rng(0)
    res=[run_h(df,use,H,args.cv,args.target_cov,args.cal_frac,log,
               collect_imp=(H==6), rng=rng) for H in (1,3,6)]
    imp=res[-1].pop("_imp",{})            # важность отдельно, не в таблицу
    for r in res: r.pop("_imp",None)
    out=pd.DataFrame(res)
    log("\n"+"="*70)
    log("=== СВОДНАЯ ТАБЛИЦА ПО ГОРИЗОНТАМ ===")
    log("="*70)
    log(out.to_string(index=False))
    log("\nКак читать:")
    log(" • skill_vs_persist > 0 — модель полезнее, чем 'оставить как есть'.")
    log(" • R2_модель обманчив сам по себе: на инерционном ряду он высок и у")
    log("   'тупого способа' (R2_persistence). Смотрите на РАЗНИЦУ между ними.")
    log(" • покрытие_до  — фактическое покрытие интервала ДО калибровки;")
    log("   покрытие_CQR — ПОСЛЕ конформной калибровки, должно выйти на цель.")
    log("   Если покрытие_до < цели — интервалы были слишком узкими; CQR их раздвинул.")

    # ── ВАЖНОСТЬ ПРИЗНАКОВ (permutation, на горизонте 30 мин) ──
    if imp:
        log("\n"+"="*70)
        log("=== ВАЖНОСТЬ ПРИЗНАКОВ (permutation, горизонт 30 мин) ===")
        log("="*70)
        log("прирост MAE при перемешивании признака; больше = важнее. Топ-18:")
        order=sorted(imp.items(), key=lambda kv:-kv[1])
        newset=set(sum(groups.values(),[]))
        for k_,v_ in order[:18]:
            tag="NEW" if k_ in newset else "   "
            bar="#"*int(max(0,v_)*40)
            log(f"  [{tag}] {k_:16s} {v_:+.3f}  {bar}")
        # сводка по группам
        log("\n  вклад по группам (сумма важностей):")
        gsum={g:sum(imp.get(c,0) for c in cols) for g,cols in groups.items()}
        gsum["базовые"]=sum(imp.get(c,0) for c in base)
        for g,s in sorted(gsum.items(), key=lambda kv:-kv[1]):
            log(f"    {g:14s}: {s:+.3f}")
    if logfile: logfile.close(); print(f"\n[лог сохранён: {args.log}]")

if __name__=="__main__":
    raise SystemExit(main())
