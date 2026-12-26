"""Turn results/raw and results/extras into tables, the rule of thumb and figures.

    python scripts/analyse.py dev    # development tables + SELECT the rule threshold
    python scripts/analyse.py test   # apply the frozen threshold to SEIR, make figures
"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from idstudy.models import SCENARIOS, DEV, NOISE

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW, EXT, RES, FIG = (os.path.join(ROOT, p) for p in ("results/raw", "results/extras", "results", "figures"))
METHODS = ["hmc", "pl", "lap", "vif", "vim", "pinn"]
LABEL = dict(hmc="NUTS", pl="Profile likelihood", lap="MAP-Laplace", vif="VI full-rank",
             vim="VI mean-field", pinn="PINN-Laplace")
W = 1.959964
STRUCT = {("sir_sus", p) for p in ("beta", "rho", "i0", "s0")} | {("lv_prey", "beta"), ("lv_prey", "y0")}


def load(s, i, w, m):
    f = "vi" if m in ("vif", "vim") else m
    d = dict(np.load(f"{RAW}/{s}__n{i}__w{w}__{f}.npz"))
    if f == "vi":
        d = {k[4:]: v for k, v in d.items() if k.startswith(m + "_")}
    return d


def cell_table(names):
    rows = []
    for s in names:
        for i in range(3):
            for w in range(3):
                h = load(s, i, w, "hmc")
                ok = h["rhat"].max(1) <= 1.01
                con = np.median(1 - h["sd"] ** 2, axis=0)
                for m in METHODS:
                    d = load(s, i, w, m)
                    u = d["u"]
                    for j, p in enumerate(SCENARIOS[s].params):
                        c = np.abs(2 * u[:, j] - 1)
                        x = np.sort(u[:, j]); n = len(x)
                        ks = max(np.max(np.arange(1, n + 1) / n - x), np.max(x - np.arange(n) / n))
                        r = dict(scenario=s, noise=NOISE[i], window=w, param=p, method=m, n=n,
                                 cov50=(c <= .5).mean(), cov95=(c <= .95).mean(), ks=ks,
                                 sbc_reject=ks > 1.358 / (np.sqrt(n) + .12 + .11 / np.sqrt(n)),
                                 contraction=con[j],
                                 cls="identified" if con[j] >= .9 else "weak" if con[j] >= .5 else "not identified")
                        if len(ok) >= n:
                            r["cov95_converged_only"] = (c <= .95)[ok[:n]].mean() if ok[:n].any() else np.nan
                        if m == "pl":
                            r["pl_open"] = d["open"][:, j].mean()
                        rows.append(r)
    return pd.DataFrame(rows)


def per_dataset(names, cheap):
    """One row per (data set, parameter): Laplace sd (predictor) and failure label."""
    rows = []
    for s in names:
        for i in range(3):
            for w in range(3):
                h, lap, c = load(s, i, w, "hmc"), load(s, i, w, "lap"), load(s, i, w, cheap)
                n = len(c["sd"])
                ratio = 2 * W * c["sd"] / np.maximum(h["hi"][:n] - h["lo"][:n], 1e-12)
                shift = np.abs(c["mean"] - h["mean"][:n]) / np.maximum(h["sd"][:n], 1e-12)
                fail = (np.abs(ratio - 1) > .25) | (shift > .25)
                for a in range(n):
                    for j, p in enumerate(SCENARIOS[s].params):
                        rows.append((s, i, w, p, lap["sd"][a, j], bool(fail[a, j]),
                                     bool(h["rhat"][a].max() <= 1.01)))
    return pd.DataFrame(rows, columns="scenario noise window param lap_sd fail converged".split())


def auc(score, label):
    r = pd.Series(score).rank().to_numpy()
    n1 = label.sum(); n0 = len(label) - n1
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def rule_stats(df, t):
    flag, fail = (df.lap_sd > t).to_numpy(), df.fail.to_numpy()
    return dict(n=len(df), base_rate=fail.mean(), auc=auc(df.lap_sd.to_numpy(), fail),
                threshold=t, sensitivity=flag[fail].mean(), specificity=(~flag)[~fail].mean(),
                fail_rate_if_passed=fail[~flag].mean(), fail_rate_if_flagged=fail[flag].mean(),
                share_passed=(~flag).mean())


def summarise(tab, name):
    tab.to_csv(f"{RES}/{name}_cells.csv", index=False)
    g = tab.groupby(["method", "cls"]).agg(cov50=("cov50", "mean"), cov95=("cov95", "mean"),
                                            cov95_conv=("cov95_converged_only", "mean"),
                                            worst95=("cov95", "min"), sbc_reject=("sbc_reject", "mean"),
                                            cells=("cov95", "size")).round(3)
    g.to_csv(f"{RES}/{name}_summary.csv")
    print(g.to_string())


def dev():
    summarise(cell_table(DEV), "dev")
    d = per_dataset(DEV, "lap")
    grid = np.round(np.arange(.02, .81, .01), 2)
    youden = [rule_stats(d, t) for t in grid]
    best = max(youden, key=lambda r: r["sensitivity"] + r["specificity"])
    rule = dict(predictor="Laplace posterior sd / prior sd", threshold=float(best["threshold"]),
                selected_on=list(DEV), criterion="max Youden J for MAP-Laplace failure")
    json.dump(rule, open(f"{RES}/rule_frozen.json", "w"), indent=2)
    out = {m: rule_stats(per_dataset(DEV, m), rule["threshold"]) for m in ("lap", "vif", "vim", "pinn")}
    out["lap_converged_only"] = rule_stats(d[d.converged], rule["threshold"])
    t = pd.DataFrame(out).T; t.to_csv(f"{RES}/rule_dev.csv"); print(t.round(3).to_string())


def extras():
    rows = []
    for f in sorted(glob.glob(f"{EXT}/*.npz")):
        kind, *rest = os.path.basename(f)[:-4].split("__")
        d = np.load(f)
        if kind == "prior":
            s = rest[0]
            for p, v in zip(SCENARIOS[s].params, d["sd_natural"]):
                rows.append(dict(kind=kind, case="__".join(rest), param=p, sd=v, rhat=float(d["rhat"].max())))
            continue
        s = rest[0] if kind != "ens" else rest[0]
        for j, p in enumerate(SCENARIOS[s].params):
            r = dict(kind=kind, case="__".join(rest), param=p)
            if "u" in d:
                c = np.abs(2 * d["u"][:, j] - 1)
                r.update(cov50=(c <= .5).mean(), cov95=(c <= .95).mean())
            else:
                r["cov95"] = ((d["lo"][:, j] <= d["ztrue"][:, j]) & (d["ztrue"][:, j] <= d["hi"][:, j])).mean()
            if "lo" in d:
                r["width"] = np.median(d["hi"][:, j] - d["lo"][:, j])
            rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/extras.csv", index=False); print(t.round(3).to_string(index=False))


def figures(tab):
    os.makedirs(FIG, exist_ok=True)
    h = tab[tab.method == "hmc"]
    keys = [(s, p) for s in SCENARIOS for p in SCENARIOS[s].params]
    M = np.array([[h[(h.scenario == s) & (h.param == p) & (h.noise == nz) & (h.window == w)].contraction.iloc[0]
                   for nz in NOISE for w in range(3)] for s, p in keys])
    fig, ax = plt.subplots(figsize=(9, 10))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(9), [f"σ={n}\n{['short','medium','long'][w]}" for n in NOISE for w in range(3)], fontsize=8)
    ax.set_yticks(range(len(keys)), [f"{s}: {p}" + (" †" if (s, p) in STRUCT else "") for s, p in keys], fontsize=8)
    for a in range(M.shape[0]):
        for b in range(9):
            ax.text(b, a, f"{M[a,b]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if M[a, b] < .6 else "black")
    ax.set_title("Identifiability map: median NUTS contraction\n(≥0.9 identified, 0.5–0.9 weak, <0.5 not identified)\n† structurally unidentifiable: contraction comes from the prior and links to other parameters")
    fig.colorbar(im, ax=ax, shrink=.6); fig.tight_layout(); fig.savefig(f"{FIG}/identifiability_map.png", dpi=170)
    plt.close(fig)
    cls = ["identified", "weak", "not identified"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, m in enumerate(METHODS):
        t = tab[tab.method == m]
        ax.bar(np.arange(3) + (k - 2.5) * .13, [t[t.cls == c].cov95.mean() for c in cls], .12, label=LABEL[m])
    ax.axhline(.95, color="k", ls="--", lw=1); ax.set_xticks(range(3), cls); ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean coverage of 95% intervals"); ax.legend(fontsize=8, ncol=3, loc="lower center")
    fig.tight_layout(); fig.savefig(f"{FIG}/coverage_by_class.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        dev(); extras()
    else:
        t = cell_table(["seir"]); summarise(t, "seir")
        thr = json.load(open(f"{RES}/rule_frozen.json"))["threshold"]
        out = pd.DataFrame({m: rule_stats(per_dataset(["seir"], m), thr) for m in ("lap", "vif", "vim", "pinn")}).T
        out.to_csv(f"{RES}/rule_seir.csv"); print(out.round(3).to_string())
        figures(pd.concat([cell_table(DEV), t]))
