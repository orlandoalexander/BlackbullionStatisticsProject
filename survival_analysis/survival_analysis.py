"""Time-varying Cox model on the sanitised simulated data (Section 4.3).
Run from the repository root:  python survival_analysis/survival_analysis.py [--seeds 30]
Needs numpy, pandas, scipy, matplotlib and lifelines (0.30.3 was used). Outputs are written to the current folder.
Hidden traits are used only to CHECK the fitted model, never as inputs (except the labelled 'oracle' fit)."""
import sys, json, argparse
from pathlib import Path
_SIM = Path(__file__).resolve().parent.parent / "simulating_data"
sys.path[:0] = [str(_SIM / "unsanitised_data"), str(_SIM / "sanitised_data")]
import numpy as np, pandas as pd
from lifelines import CoxTimeVaryingFitter
from scipy.stats import spearmanr, chi2, rankdata
import simulate_unsanitised_data as su
import generate_sanitised_data as sg

COVS = {"ratio": "Outflow/inflow ratio, last 4 weeks", "od": "Overdraft fee, last 2 weeks",
        "unp": "Unpaid transaction, last 2 weeks", "bnpl": "Buy-now-pay-later, last 4 weeks",
        "cards": "Credit card payment, last 4 weeks", "debt": "Debt management, last 4 weeks",
        "gamble": "Gambling, last 4 weeks", "smoke": "Smoking and vaping, last 4 weeks",
        "intl": "International student", "pt": "Part-time student", "russell": "Russell Group",
        "stem": "STEM course", "endterm": "End-of-term week", "summer": "Summer vacation week"}


def midpoint(label):
    lo, hi = sg.parse_range(label)
    return lo * 1.25 if np.isinf(hi) else (lo + hi) / 2


def build(seed):
    sim = su.simulate(seed=seed, verbose=False)
    tab = sg.sanitised_tables(sim)
    tx, fund, det = tab["Transactions"], tab["Funding Applications"], tab["Student Details"]
    ids = det["Student UUID"].to_numpy(); n, W = len(ids), su.N_WEEKS
    i = np.searchsorted(ids, tx["Student UUID"].to_numpy())
    t = su.week_lookup(tx["Year"], tx["Week"]).astype(int)
    active = np.zeros((n, W), bool); active[i, t] = True
    inflow = tx["Inflow"].notna().to_numpy()
    lab = tx["Inflow"].fillna(tx["Outflow"])
    amt = lab.map({l: midpoint(l) for l in lab.unique()}).to_numpy(float)
    def weekly(mask, values):
        a = np.zeros((n, W)); np.add.at(a, (i[mask], t[mask]), values[mask]); return a
    money_in, money_out = weekly(inflow, amt), weekly(~inflow, amt)
    def recent(category, k):
        m = (tx["Category"].to_numpy() == category) & ~inflow
        return su.trailing_sum(weekly(m, np.ones(len(tx))), k) > 0
    ratio = np.clip(su.trailing_sum(money_out, 4) / np.maximum(su.trailing_sum(money_in, 4), 1) - 1, -0.8, 1.5)
    X = {"ratio": ratio, "od": recent("overdraft_fees", 2), "unp": recent("unpaid_transactions", 2),
         "bnpl": recent("buy_now_pay_later", 4), "cards": recent("credit_cards", 4),
         "debt": recent("debt_management", 4), "gamble": recent("gambling_and_betting", 4),
         "smoke": recent("smoking_and_vaping", 4)}
    # first HARDSHIP application is the event
    h = fund[fund["Type of Fund"] == "Hardship Fund"].copy()
    h["t"] = su.week_lookup(h["Year"], h["Week"]).astype(int)
    first = h.groupby("Student UUID")["t"].min()
    event_wk = np.full(n, -1); event_wk[np.searchsorted(ids, first.index.to_numpy())] = first.to_numpy()
    at_risk = np.zeros_like(active); at_risk[:, 1:] = active[:, 1:] & active[:, :-1]
    weeks = np.arange(W)
    at_risk &= (event_wk[:, None] < 0) | (weeks[None, :] <= event_wk[:, None])
    s, w = np.nonzero(at_risk)
    origin = np.full(n, W); np.minimum.at(origin, s, w)
    d = pd.DataFrame({"id": s, "week": w, "start": w - origin[s], "stop": w - origin[s] + 1,
                      "event": (w == event_wk[s]).astype(int)})
    for k, v in X.items():
        d[k] = v[s, w].astype(float)
    d["intl"] = (det["Student Type"].to_numpy() == "International")[s].astype(float)
    d["pt"] = (det["Course Intensity"].to_numpy() == "Part Time")[s].astype(float)
    d["russell"] = (det["University Type"].to_numpy() == "Russell Group")[s].astype(float)
    d["stem"] = (det["Course Type"].to_numpy() == "STEM")[s].astype(float)
    iso = su.WEEK_NO[w]
    d["endterm"] = np.isin(iso, [10, 11, 12, 22, 23, 24, 48, 49, 50, 51]).astype(float)
    d["summer"] = ((iso >= 25) & (iso <= 37)).astype(float)
    d["stress"] = sim["hidden"]["stress"][s]
    return d, sim


def fit(d, covs):
    m = CoxTimeVaryingFitter()
    m.fit(d[["id", "start", "stop", "event"] + covs], id_col="id", event_col="event",
          start_col="start", stop_col="stop")
    return m


def cv_concordance(d, covs, folds=5, seed=1):
    """Held-out students: at each application, the share of other at-risk students with a lower score."""
    ids = d["id"].unique(); rng = np.random.default_rng(seed); rng.shuffle(ids)
    num = den = 0.0
    for part in np.array_split(ids, folds):
        test = d["id"].isin(part)
        m = fit(d[~test], covs)
        te = d[test]; score = te[covs].to_numpy() @ m.params_[covs].to_numpy()
        for stop, ev in zip(te["stop"][te.event == 1], score[te.event.to_numpy() == 1]):
            others = score[(te["stop"].to_numpy() == stop) & (te["event"].to_numpy() == 0)]
            num += (others < ev).sum() + 0.5 * (others == ev).sum(); den += others.size
    return num / den


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=30); args = ap.parse_args()
    covs = list(COVS)
    d, sim = build(su.SEED)
    out = {"students": int(d.id.nunique()), "rows": len(d), "events": int(d.event.sum()),
           "median_weeks": float(d.groupby("id").size().median())}
    m = fit(d, covs)
    tab = m.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    tab.to_csv("hazard_ratios.csv"); print(tab.round(4).to_string())
    oracle = fit(d, covs + ["stress"])
    print("\nORACLE\n", oracle.summary[["exp(coef)", "p"]].round(4).to_string())
    out["oracle"] = oracle.summary["exp(coef)"].round(3).to_dict()
    out["c_main"] = cv_concordance(d, covs)
    out["c_oracle"] = cv_concordance(d, covs + ["stress"])
    out["c_calendar"] = cv_concordance(d, ["endterm", "summer"])
    # proportional hazards: add covariate x log(time) interactions, likelihood-ratio test
    dd = d.copy()
    for c in ["ratio", "od", "unp", "bnpl"]:
        dd[c + "_t"] = dd[c] * np.log(dd["stop"])
    mt = fit(dd, covs + [c + "_t" for c in ["ratio", "od", "unp", "bnpl"]])
    out["ph_lr"] = 2 * (mt.log_likelihood_ - m.log_likelihood_); out["ph_p"] = float(chi2.sf(out["ph_lr"], 4))
    # hidden stress against the student's average behavioural score
    behav = ["ratio", "od", "unp", "bnpl", "cards", "debt", "gamble", "smoke"]
    d["score"] = d[behav].to_numpy() @ m.params_[behav].to_numpy()
    per = d.groupby("id")[["score", "stress"]].mean()
    out["spearman_stress"] = float(spearmanr(per.score, per.stress)[0])
    q = pd.qcut(per.score.rank(method="first"), 5, labels=False)
    out["stress_by_score_fifth"] = per.groupby(q).stress.mean().round(3).tolist()
    h = sim["hidden"]; sid = per.index.to_numpy(); applied = d.groupby("id").event.max().to_numpy()
    traits = {"High stress": h["stress"] > 0.66, "Low income": h["income"] == 0, "Gambler": h["gambler"],
              "Has a child": h["child"], "Mortgage": h["mortgage"], "Smoker": h["smoker"], "Older": h["older"]}
    rows = []
    for name, v in traits.items():
        y = np.asarray(v).astype(bool)[sid]; n1 = int(y.sum())
        auc = (rankdata(per.score)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
        rows.append((name, n1, applied[y].mean(), applied[~y].mean(), auc))
    tr = pd.DataFrame(rows, columns=["trait", "students", "applied_with", "applied_without", "auc"])
    tr.to_csv("hidden_traits.csv", index=False); print("\n", tr.round(3).to_string(index=False))
    band = pd.cut(d.stress, [-1, .33, .66, 2], labels=["low", "medium", "high"])
    by = d.groupby(band, observed=True)[["od", "unp", "bnpl", "cards", "debt", "gamble", "event"]].mean()
    print("\nshare of at-risk weeks by hidden stress band\n", by.round(4).to_string())
    out["by_band"] = by.round(4).to_dict()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.8))
    order = list(COVS)[::-1]; y = np.arange(len(order)); r = tab.loc[order]
    ax.errorbar(r["exp(coef)"], y, xerr=[r["exp(coef)"] - r["exp(coef) lower 95%"], r["exp(coef) upper 95%"] - r["exp(coef)"]],
                fmt="o", ms=6, lw=1.5, color="#2a78d6", ecolor="#2a78d6")
    ax.axvline(1, lw=1, color="#52514e"); ax.set_xscale("log")
    ax.set_xticks([0.03, 0.1, 0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.03", "0.1", "0.25", "0.5", "1", "2", "4"])
    ax.minorticks_off(); ax.set_yticks(y); ax.set_yticklabels([COVS[c] for c in order])
    ax.grid(axis="x", color="#e5e4e0", lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Hazard ratio with 95% confidence interval (log scale)"); fig.tight_layout()
    fig.savefig("hazard_ratios.pdf"); fig.savefig("hazard_ratios.png", dpi=130)
    # repeat on fresh simulations to separate stable findings from chance
    rec, orc = [], []
    for k in range(args.seeds):
        dk, _ = build(1000 + k); mk = fit(dk, covs)
        s = mk.summary
        orc.append(fit(dk, covs + ["stress"]).summary["exp(coef)"])
        rec.append(pd.DataFrame({"hr": s["exp(coef)"], "up": s["exp(coef) lower 95%"] > 1,
                                 "down": s["exp(coef) upper 95%"] < 1, "seed": k, "events": dk.event.sum()}))
    if rec:
        rr = pd.concat(rec); agg = rr.groupby(level=0, sort=False)[["hr"]].median().join(
            rr.groupby(level=0, sort=False)[["up", "down"]].sum())
        agg["oracle_hr"] = pd.concat(orc, axis=1).median(axis=1)
        agg.to_csv("repeat_seeds.csv"); print("\nREPEATS\n", agg.round(3).to_string())
        print("oracle stress HR, median over seeds:", round(float(agg["oracle_hr"].get("stress", pd.concat(orc, axis=1).median(axis=1)["stress"])), 2))
        out["repeat_events_range"] = [int(rr.events.min()), int(rr.events.max())]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
