import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],"font.size":9})
for name, legacy, vmax, fmt in [("ori","2009-12",50,"{:.0f}"),("olist",None,0.75,"{:.1f}")]:
    ret = pd.read_csv(f"out/{name}_retention.csv", index_col=0)
    ret.columns = [int(c) for c in ret.columns]
    ret = ret.drop(columns=[0]); ret = ret.dropna(how="all")
    if name=="olist":
        ret = ret[ret.index >= "2017-01"]
    vals = ret.values.astype(float)
    fig, ax = plt.subplots(figsize=(6.3, 0.2*len(ret)+1.0))
    im = ax.imshow(vals, cmap="Greys", aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(vals.shape[1])); ax.set_xticklabels(ret.columns)
    labels = [i + ("*" if i==legacy else "") for i in ret.index]
    ax.set_yticks(range(len(ret))); ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Months since acquisition"); ax.set_ylabel("Acquisition cohort")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if not np.isnan(vals[i,j]):
                ax.text(j, i, fmt.format(vals[i,j]), ha="center", va="center", fontsize=5.2, color="white" if vals[i,j] > vmax*0.6 else "black")
    cb = plt.colorbar(im, ax=ax, fraction=0.03); cb.set_label("Retention (%)", fontsize=8)
    plt.tight_layout(); plt.savefig(f"out/{name}_fig_heat.png", dpi=300); plt.close()
    print(name, vals.shape, np.nanmax(vals))
