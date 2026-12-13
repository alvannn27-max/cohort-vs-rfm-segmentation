import pandas as pd, numpy as np, json, sys, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

SEED = 42
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],"font.size":9})

def load(name):
    if name == "ori":
        o = pd.read_pickle("data/ori_orders.pkl").rename(columns={"Customer ID":"cust","Invoice":"oid"})
        o = o[["cust","oid","date","rev"]]
        cfg = dict(name="ori", acq_start="2010-01-01", T="2010-12-01", hold_end="2011-06-01", T2="2011-06-01",
                   last_full_month="2011-11", first_month="2009-12", label="Online Retail II")
    else:
        o = pd.read_pickle("data/olist_orders.pkl").rename(columns={"customer_unique_id":"cust","order_id":"oid","order_purchase_timestamp":"date"})
        o["rev"] = o["rev"].fillna(0.0)
        o = o[["cust","oid","date","rev"]]
        cfg = dict(name="olist", acq_start="2017-01-01", T="2018-03-01", hold_end="2018-09-01", T2="2018-09-01",
                   last_full_month="2018-08", first_month="2016-09", label="Olist")
    return o, cfg

def pscore(x, higher_better=True):
    s = x if higher_better else -x
    pct = s.rank(method="min", pct=True)
    return np.ceil(pct*5).clip(1,5).astype(int)

def rule_segment(R, F, M):
    rs, fs, ms = pscore(R, False), pscore(F), pscore(M)
    fm = np.ceil((fs+ms)/2).astype(int)
    seg = np.where((rs>=4)&(fm>=4),"Champions",
          np.where((rs>=3)&(fm>=3),"Loyal",
          np.where((rs>=4)&(fm<=2),"Recent/Promising",
          np.where((rs==3)&(fm<=2),"Need Attention",
          np.where((rs<=2)&(fm>=3),"At Risk","Hibernating")))))
    return pd.Series(seg, index=R.index)

def kmeans_fit(X, k, seed=SEED, n_init=10):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)

def select_k(X, ks=range(3,9)):
    rows = []
    for k in ks:
        km = kmeans_fit(X, k)
        sil = silhouette_score(X, km.labels_, sample_size=min(10000,len(X)), random_state=SEED)
        rows.append(dict(k=k, inertia=km.inertia_, silhouette=sil, dbi=davies_bouldin_score(X, km.labels_)))
    t = pd.DataFrame(rows)
    best = int(t.loc[t.silhouette.idxmax(),"k"])
    return best, t

def cv_auc(Xd, y, seed=SEED):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), Xd, y, cv=skf, method="predict_proba")[:,1]
    return roc_auc_score(y, p), p

def paired_boot(p1, p2, y, B=1000, seed=SEED):
    rng = np.random.RandomState(seed); y = np.asarray(y); d = []
    for _ in range(B):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d); return dict(diff=float(np.mean(d)), lo=float(np.percentile(d,2.5)), hi=float(np.percentile(d,97.5)))

def auc_ci(p, y, B=1000, seed=SEED):
    rng = np.random.RandomState(seed); y = np.asarray(y); a = []
    for _ in range(B):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        a.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(a,2.5)), float(np.percentile(a,97.5))

def eta2(labels, v):
    g = pd.Series(v).groupby(np.asarray(labels))
    ssb = (g.size()*(g.mean()-np.mean(v))**2).sum()
    sst = ((np.asarray(v)-np.mean(v))**2).sum()
    return ssb/sst

def dummies(lbl):
    return pd.get_dummies(pd.Series(np.asarray(lbl)).astype(str), drop_first=True).values.astype(float)

def boot_ari(X, k, labels0, B=100, seed=SEED):
    rng = np.random.RandomState(seed); out = []
    for b in range(B):
        idx = rng.choice(len(X), len(X), replace=True)
        km = KMeans(n_clusters=k, n_init=5, random_state=int(rng.randint(1e6))).fit(X[idx])
        out.append(adjusted_rand_score(labels0, km.predict(X)))
    return float(np.mean(out)), float(np.std(out))

def rfm_table(o, cust_ids, T):
    d = o[(o.date < T) & o.cust.isin(cust_ids)]
    g = d.groupby("cust").agg(last=("date","max"), F=("oid","nunique"), M=("rev","sum"))
    g["R"] = (T - g["last"].dt.normalize()).dt.days
    return g[["R","F","M"]].reindex(cust_ids)

def traj_table(o, cust_ids, first, T, m=90):
    d = o[o.cust.isin(cust_ids)].copy()
    d["t0"] = d.cust.map(first)
    d["dd"] = (d.date.dt.normalize() - d.t0.dt.normalize()).dt.days
    d = d[(d.dd <= m) & (d.date < T)]
    out = pd.DataFrame(index=cust_ids)
    out["a1"] = d[(d.dd>=1)&(d.dd<=30)].groupby("cust").size().reindex(cust_ids).fillna(0).gt(0).astype(int)
    out["a2"] = d[(d.dd>=31)&(d.dd<=60)].groupby("cust").size().reindex(cust_ids).fillna(0).gt(0).astype(int)
    out["a3"] = d[(d.dd>=61)&(d.dd<=90)].groupby("cust").size().reindex(cust_ids).fillna(0).gt(0).astype(int)
    out["spend90"] = d.groupby("cust").rev.sum().reindex(cust_ids).fillna(0)
    t2 = d[d.dd>=1].groupby("cust").dd.min().reindex(cust_ids)
    out["t2"] = t2.fillna(m+1)
    return out

def run(name):
    o, cfg = load(name)
    T, HE, T2 = [pd.Timestamp(cfg[k]) for k in ("T","hold_end","T2")]
    res = dict(cfg=cfg)
    o = o.sort_values("date")
    first = o.groupby("cust").date.min()
    res["all_customers"] = int(o.cust.nunique()); res["all_orders"] = int(len(o))
    res["date_min"] = str(o.date.min().date()); res["date_max"] = str(o.date.max().date())
    n_all = o.groupby("cust").size()
    res["repeat_pct_all"] = float((n_all>=2).mean()*100)
    res["median_order_value"] = float(o.rev.median())

    # ---------- retention matrix (calendar months) ----------
    o["m"] = o.date.dt.to_period("M"); fm = first.dt.to_period("M")
    o["c"] = o.cust.map(fm)
    o["k"] = (o.m - o.c).apply(lambda x: x.n)
    last_full = pd.Period(cfg["last_full_month"])
    cohorts = [c for c in sorted(fm.unique()) if c <= last_full]
    maxk = 12
    ret = pd.DataFrame(index=[str(c) for c in cohorts], columns=range(0,maxk+1), dtype=float)
    sizes = fm.value_counts()
    act = o.groupby(["c","k"]).cust.nunique()
    for c in cohorts:
        for k in range(0,maxk+1):
            if c + k <= last_full:
                ret.loc[str(c),k] = act.get((c,k),0)/sizes[c]*100
    ret.to_csv(f"out/{name}_retention.csv")
    wm = {}
    for k in range(1,maxk+1):
        num=den=0
        for c in cohorts:
            if str(c) == cfg["first_month"]: continue
            if c + k <= last_full:
                num += act.get((c,k),0); den += sizes[c]
        wm[k] = num/den*100 if den else np.nan
    res["mean_retention"] = wm
    res["cohort_sizes"] = {str(c):int(sizes[c]) for c in cohorts}

    # ---------- evaluation population ----------
    acq_start = pd.Timestamp(cfg["acq_start"]); acq_end = T - pd.Timedelta(days=90)
    pop = first[(first >= acq_start) & (first < acq_end)].index.values
    res["pop_n"] = int(len(pop))
    rfm = rfm_table(o, pop, T)
    tr = traj_table(o, pop, first, T)
    hold = o[(o.date >= T) & (o.date < HE) & o.cust.isin(pop)]
    y = pd.Series(0, index=pop); y[hold.cust.unique()] = 1
    rev_h = hold.groupby("cust").rev.sum().reindex(pop).fillna(0)
    res["base_repeat_rate"] = float(y.mean()*100)
    res["pop_repeat_pct_in_calib"] = float((rfm.F>=2).mean()*100)
    res["pop_first90_repeat_pct"] = float(((tr.a1+tr.a2+tr.a3)>0).mean()*100)

    # features
    Xr = np.column_stack([np.log1p(rfm.R), np.log1p(rfm.F), np.log1p(rfm.M.clip(lower=0))])
    Xr = StandardScaler().fit_transform(Xr)
    Xt = np.column_stack([tr.a1, tr.a2, tr.a3, np.log1p(tr.spend90.clip(lower=0)), tr.t2])
    Xt_s = StandardScaler().fit_transform(Xt)

    # rule-based
    rb = rule_segment(rfm.R, rfm.F, rfm.M)
    # clustered RFM
    kr, tabr = select_k(Xr); tabr.to_csv(f"out/{name}_ksel_rfm.csv", index=False)
    kmr = kmeans_fit(Xr, kr); lr = kmr.labels_
    # trajectory clusters
    kt, tabt = select_k(Xt_s); tabt.to_csv(f"out/{name}_ksel_traj.csv", index=False)
    kmt = kmeans_fit(Xt_s, kt); lt = kmt.labels_
    res.update(k_rfm=kr, k_traj=kt)
    res["sil_rfm"] = float(tabr.set_index("k").loc[kr,"silhouette"]); res["dbi_rfm"] = float(tabr.set_index("k").loc[kr,"dbi"])
    res["sil_traj"] = float(tabt.set_index("k").loc[kt,"silhouette"]); res["dbi_traj"] = float(tabt.set_index("k").loc[kt,"dbi"])

    # early-window RFM (like-for-like information: first 90 days only)
    T90 = lambda cid: None
    d = o[o.cust.isin(pop)].copy(); d["t0"] = d.cust.map(first)
    d["dd"] = (d.date.dt.normalize() - d.t0.dt.normalize()).dt.days
    de = d[d.dd <= 90]
    g = de.groupby("cust").agg(last=("dd","max"), F=("oid","nunique"), M=("rev","sum")).reindex(pop)
    Re = 90 - g["last"]
    Xe = StandardScaler().fit_transform(np.column_stack([np.log1p(Re), np.log1p(g.F), np.log1p(g.M.clip(lower=0))]))
    ke, tabe = select_k(Xe); kme = kmeans_fit(Xe, ke); le = kme.labels_
    res["k_rfm_early"] = ke; res["sil_rfm_early"] = float(tabe.set_index("k").loc[ke,"silhouette"]); res["dbi_rfm_early"] = float(tabe.set_index("k").loc[ke,"dbi"])

    # profiles
    def prof(labels, frame, extra=None):
        df = frame.copy(); df["seg"] = np.asarray(labels); df["y"] = y.values; df["rev_h"] = rev_h.values
        p = df.groupby("seg").agg(n=("y","size"), repeat_rate=("y","mean"), hold_rev_mean=("rev_h","mean"), **(extra or {}))
        p["share_pct"] = p.n/len(df)*100; p["repeat_rate"] *= 100
        return p
    prof_r = prof(lr, rfm, dict(R=("R","mean"),F=("F","mean"),M=("M","mean"))).sort_values("M", ascending=False)
    prof_rb = prof(rb.values, rfm, dict(R=("R","mean"),F=("F","mean"),M=("M","mean"))).sort_values("repeat_rate", ascending=False)
    trf = tr.copy(); trf["active_followups"] = tr.a1+tr.a2+tr.a3
    prof_t = prof(lt, trf, dict(active_followups=("active_followups","mean"), t2=("t2","mean"), spend90=("spend90","mean"))).sort_values("repeat_rate", ascending=False)
    prof_r.to_csv(f"out/{name}_prof_rfm.csv"); prof_rb.to_csv(f"out/{name}_prof_rule.csv"); prof_t.to_csv(f"out/{name}_prof_traj.csv")

    # predictive validity
    PRED = {}
    def evalset(labels, nm=None):
        D = dummies(labels)
        a, p = cv_auc(D, y.values)
        if nm: PRED[nm] = p
        return dict(auc=float(a), eta2_raw=float(eta2(labels, rev_h.values)), eta2_log=float(eta2(labels, np.log1p(rev_h.values))))
    res["eval"] = {
        "Rule-based RFM": evalset(rb.values, "Rule-based RFM"),
        "Clustered RFM": evalset(lr, "Clustered RFM"),
        "Cohort-trajectory clusters": evalset(lt, "Cohort-trajectory clusters"),
        "RFM (first 90 days only)": evalset(le, "RFM (first 90 days only)"),
    }
    Dc = np.column_stack([dummies(lr), dummies(lt)])
    a_c, p_c = cv_auc(Dc, y.values); PRED["Combined RFM + cohort"] = p_c
    res["eval"]["Combined RFM + cohort"] = dict(auc=float(a_c),
        eta2_raw=float(eta2(pd.Series(lr).astype(str)+"_"+pd.Series(lt).astype(str), rev_h.values)),
        eta2_log=float(eta2(pd.Series(lr).astype(str)+"_"+pd.Series(lt).astype(str), np.log1p(rev_h.values))))
    a_x, p_x = cv_auc(Xr, y.values); PRED["Reference: continuous log-RFM"] = p_x
    res["eval"]["Reference: continuous log-RFM"] = dict(auc=float(a_x), eta2_raw=np.nan, eta2_log=np.nan)
    for nm_, p_ in PRED.items():
        lo_, hi_ = auc_ci(p_, y.values); res["eval"][nm_]["auc_lo"] = lo_; res["eval"][nm_]["auc_hi"] = hi_
    res["paired"] = {}
    for a_, b_ in [("Rule-based RFM","Cohort-trajectory clusters"),("Clustered RFM","Cohort-trajectory clusters"),
                   ("Combined RFM + cohort","Clustered RFM"),("Combined RFM + cohort","Rule-based RFM"),
                   ("Cohort-trajectory clusters","RFM (first 90 days only)"),("Clustered RFM","RFM (first 90 days only)")]:
        res["paired"][a_+" vs "+b_] = paired_boot(PRED[a_], PRED[b_], y.values)

    # bootstrap stability
    res["boot"] = {}
    for nm, X, k, L in [("Clustered RFM", Xr, kr, lr), ("Cohort-trajectory clusters", Xt_s, kt, lt), ("RFM (first 90 days only)", Xe, ke, le)]:
        mu, sd = boot_ari(X, k, L); res["boot"][nm] = dict(mean=mu, sd=sd)

    # temporal migration of RFM segments (T -> T2), same customers
    rfm2 = rfm_table(o, pop, T2)
    X2 = StandardScaler().fit_transform(np.column_stack([np.log1p(rfm2.R), np.log1p(rfm2.F), np.log1p(rfm2.M.clip(lower=0))]))
    l2 = kmeans_fit(X2, kr).labels_
    rb2 = rule_segment(rfm2.R, rfm2.F, rfm2.M)
    res["migration"] = dict(clustered_ari=float(adjusted_rand_score(lr, l2)), rule_ari=float(adjusted_rand_score(rb.values, rb2.values)))
    # cross-tab / agreement RFM vs trajectory
    res["agreement"] = dict(ari_rfm_traj=float(adjusted_rand_score(lr, lt)), ari_rule_traj=float(adjusted_rand_score(rb.values, lt)))
    ct = pd.crosstab(pd.Series(lr,name="rfm"), pd.Series(lt,name="traj")); ct.to_csv(f"out/{name}_crosstab.csv")

    # ---------- figures ----------
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for t, lab, mk, ls in [(tabr, "Clustered RFM", "o", "-"), (tabt, "Cohort-trajectory", "s", "--")]:
        ax[0].plot(t.k, t.silhouette, marker=mk, ls=ls, color="black", label=lab)
        ax[1].plot(t.k, t.dbi, marker=mk, ls=ls, color="black", label=lab)
    ax[0].set_xlabel("Number of clusters (k)"); ax[0].set_ylabel("Silhouette index"); ax[1].set_xlabel("Number of clusters (k)"); ax[1].set_ylabel("Davies–Bouldin index")
    ax[0].legend(frameon=False, fontsize=8); plt.tight_layout(); plt.savefig(f"out/{name}_fig_ksel.png", dpi=300); plt.close()

    vals = ret.values.astype(float)
    fig, ax = plt.subplots(figsize=(6.3, 0.22*len(ret)+1.0))
    im = ax.imshow(vals, cmap="Greys", aspect="auto", vmin=0, vmax=np.nanpercentile(vals[:,1:], 95) if name=="olist" else 60)
    ax.set_xticks(range(0,maxk+1)); ax.set_yticks(range(len(ret))); ax.set_yticklabels(ret.index, fontsize=6.5)
    ax.set_xlabel("Months since acquisition"); ax.set_ylabel("Acquisition cohort")
    for i in range(vals.shape[0]):
        for j in range(1, vals.shape[1]):
            if not np.isnan(vals[i,j]): ax.text(j, i, f"{vals[i,j]:.0f}" if name=="ori" else f"{vals[i,j]:.1f}", ha="center", va="center", fontsize=5.2, color="white" if vals[i,j] > (30 if name=="ori" else np.nanpercentile(vals[:,1:],95)*0.6) else "black")
    cb = plt.colorbar(im, ax=ax, fraction=0.03); cb.set_label("Retention (%)", fontsize=8)
    plt.tight_layout(); plt.savefig(f"out/{name}_fig_heat.png", dpi=300); plt.close()

    json.dump(res, open(f"out/{name}_results.json","w"), indent=1, default=lambda x: None if (isinstance(x,float) and np.isnan(x)) else str(x))
    return res

if __name__ == "__main__":
    r = run(sys.argv[1])
    print(json.dumps({k:v for k,v in r.items() if k not in ("cohort_sizes","mean_retention")}, indent=1, default=str))
    print("mean retention k=1..6:", {k: round(v,2) for k,v in r["mean_retention"].items() if k<=6})
