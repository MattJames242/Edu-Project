"""Public health grant cuts and population health: a continuous-treatment DiD.

Policy: from 2015/16 the ring-fenced public health grant to English councils was cut
(an in-year cut in 2015/16, then about 2.5% a year to 2019/20). Cuts were roughly the
same percentage everywhere, so the cut in pounds per head was largest where the
grant per head was largest (mostly deprived, urban councils).

Treatment (dose): cut in grant per head, 2015/16 baseline to 2019/20 (GBP, cash),
from DHSC allocation tables on gov.uk.

Outcomes (OHID Fingertips, upper-tier councils):
  - adult smoking prevalence, % (Annual Population Survey), 2011-2025
  - under-18 conception rate per 1,000 women aged 15-17, 2010-2023
  - deaths from drug misuse per 100,000 (3-year pooled; labelled by the last year)

Design: y_it = a_i + g_t + sum_t b_t (dose_i x year_t), ref year 2015, weighted by
population, SEs clustered by council. b_t = effect of a GBP 10 per head larger cut.
Robustness: region x year FE; IMD 2019 score x year FE (deprivation-specific trends).
Run: python3 public_health_grant/analysis.py
"""
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.did import dose_event_study, style, title, shade_post, coef_plot, BLUE, ORANGE, GREY

D = HERE / "data"
OUT = HERE / "output"
REF = 2015
OUTCOMES = {
    "smoking": ("fingertips_92443.csv", "Adult smoking prevalence, %", 2011),
    "u18_conceptions": ("fingertips_20401.csv", "Under-18 conceptions per 1,000", 2010),
    "drug_deaths": ("fingertips_92432.csv", "Drug misuse deaths per 100,000 (3-yr)", 2010),
}


def grant():
    a = pd.read_excel(D / "ph_allocations_2016_17.xlsx", "allocations 2016 and 2017", header=None, skiprows=6)
    a = a.iloc[:, [0, 1, 3]].dropna()
    a.columns = ["code", "name", "ph1516"]
    b = pd.read_excel(D / "ph_allocations_2019_20.xlsx", header=None, skiprows=8)
    b = b.iloc[:, [0, 9]].dropna()
    b.columns = ["code", "ph1920"]
    g = a.merge(b, on="code")
    g = g[g.code.astype(str).str.match(r"E0[689]|E10") & ~g.code.isin(["E09000001", "E06000053"])]  # drop City of London, Scilly
    for c in ["ph1516", "ph1920"]:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g["cut_per_head"] = g.ph1516 - g.ph1920
    g["cut_pct"] = 100 * g.cut_per_head / g.ph1516
    g["dose"] = g.cut_per_head / 10          # per GBP 10 per head
    g["dose_pct"] = g.cut_pct / 5            # per 5 percentage points larger % cut
    g.to_csv(D / "grant_cut_by_council.csv", index=False)
    return g


def outcome(file, start):
    d = pd.read_csv(D / file)
    tp = d["Time period"].astype(str)
    single = tp.str.fullmatch(r"\d{4}")
    pooled3 = tp.str.fullmatch(r"\d{4} - \d{2}")
    # annual series where available (smoking, conceptions); else 3-year pooled (drug deaths)
    d = d[single].copy() if single.any() else d[pooled3].copy()
    t = d["Time period"].astype(str)
    d["year"] = np.where(t.str.len() == 4, t.str[:4], t.str[:2] + t.str[-2:]).astype(int)
    d = d[d.year >= start].rename(columns={"Area Code": "unit", "Value": "y", "Denominator": "pop"})
    d = d.dropna(subset=["y"])
    d["pop"] = d["pop"].fillna(d.groupby("unit")["pop"].transform("mean"))
    return d[["unit", "year", "y", "pop"]]


def pooled_dose(d, extra=""):
    d = d.copy()
    d["post1"] = d.dose * d.year.between(2016, 2019)
    d["post2"] = d.dose * (d.year >= 2020)
    m = smf.wls("y ~ post1 + post2 + C(unit) + C(year)" + extra, data=d, weights=d["pop"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.unit)[0]})
    return {k: [m.params[k], m.bse[k], m.pvalues[k]] for k in ["post1", "post2"]}


def main():
    g = grant()
    reg = pd.read_csv(D / "region_lookup.csv").rename(columns={"Area Code": "unit", "Parent Name": "region"})
    imd = pd.read_csv(D / "fingertips_93553_imd.csv")
    imd = imd[imd["Area Type"].str.contains("UA|Count", na=False)][["Area Code", "Value"]]
    imd.columns = ["unit", "imd"]
    res = {"dose": {"n_councils": int(len(g)), "cut_per_head_mean": g.cut_per_head.mean(),
                    "cut_per_head_p10_p90": [g.cut_per_head.quantile(.1), g.cut_per_head.quantile(.9)],
                    "cut_pct_mean": g.cut_pct.mean(),
                    "cut_pct_p10_p90": [g.cut_pct.quantile(.1), g.cut_pct.quantile(.9)],
                    "corr_pct_cut_with_imd": float(g.merge(imd, left_on="code", right_on="unit")[["cut_pct", "imd"]].corr().iloc[0, 1]),
                    "corr_cut_with_imd": float(g.merge(imd, left_on="code", right_on="unit")[["cut_per_head", "imd"]].corr().iloc[0, 1])}}
    es = {}
    for k, (f, lab, start) in OUTCOMES.items():
        d = outcome(f, start).merge(g[["code", "dose", "dose_pct"]], left_on="unit", right_on="code")
        d = d.merge(reg[["unit", "region"]], on="unit", how="left").merge(imd, on="unit", how="left")
        d = d.dropna(subset=["region", "imd"])
        # control terms built by hand, leaving out the first year (and first region) so
        # they are not collinear with the council and year fixed effects
        yrs = sorted(d.year.unique())[1:]
        regs = sorted(d.region.unique())[1:]
        imd_terms, reg_terms = [], []
        for y in yrs:
            d[f"imd_{y}"] = d.imd * (d.year == y)
            imd_terms.append(f"imd_{y}")
            for r_i, r in enumerate(regs):
                d[f"r{r_i}_{y}"] = ((d.region == r) & (d.year == y)).astype(int)
                reg_terms.append(f"r{r_i}_{y}")
        X_IMD = " + " + " + ".join(imd_terms)
        X_REG = " + " + " + ".join(reg_terms)
        t, p = dose_event_study(d, "y", "dose", REF, w="pop")
        t_r, p_r = dose_event_study(d, "y", "dose", REF, w="pop", extra=X_REG)
        t_i, p_i = dose_event_study(d, "y", "dose", REF, w="pop", extra=X_IMD)
        t_p, p_p = dose_event_study(d, "y", "dose_pct", REF, w="pop")
        t_p.to_csv(OUT / f"event_study_{k}_pct_cut.csv", index=False)
        es[k] = (t, t_i, t_p)
        t.to_csv(OUT / f"event_study_{k}.csv", index=False)
        t_i.to_csv(OUT / f"event_study_{k}_imd_trends.csv", index=False)
        res[k] = {"n_councils": int(d.unit.nunique()), "mean_2015": float(d[d.year == REF].y.mean()),
                  "pretrend_p": p, "pretrend_p_region_x_year": p_r, "pretrend_p_imd_x_year": p_i,
                  "pooled": pooled_dose(d), "pooled_imd_trends": pooled_dose(d, X_IMD),
                  "pct_cut_pretrend_p": p_p,
                  "pct_cut_pooled": pooled_dose(d.assign(dose=d.dose_pct))}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))

    fig, ax = plt.subplots(1, 3, figsize=(9, 3.4), gridspec_kw={"width_ratios": [0.85, 1, 1]})
    a = ax[0]; style(a)
    gi = g.merge(imd, left_on="code", right_on="unit")
    a.scatter(gi.imd, gi.cut_per_head, s=9, color=BLUE, alpha=0.7, lw=0)
    b1, b0 = np.polyfit(gi.imd, gi.cut_per_head, 1)
    xs = np.linspace(gi.imd.min(), gi.imd.max(), 10)
    a.plot(xs, b0 + b1 * xs, color=ORANGE, lw=1.5)
    a.set_xlabel("Deprivation score (IMD 2019)", fontsize=7.5, color="#666666")
    title(a, "Grant cut 2015/16-2019/20, £/head")
    a = ax[1]; style(a)
    t, t_i, _ = es["drug_deaths"]
    shade_post(a, REF + 0.5, t.year.max() + 0.5, "cuts")
    coef_plot(a, t.year, t, color=BLUE, offset=-0.15, label="baseline")
    coef_plot(a, t_i.year, t_i, color=GREY, offset=0.15, label="+ deprivation trends")
    a.legend(frameon=False, fontsize=7, loc="upper left")
    title(a, "Drug deaths /100k: £10/head cut")
    a.set_xticks(range(2010, 2025, 2))
    a = ax[2]; style(a)
    _, _, t_p = es["u18_conceptions"]
    shade_post(a, REF + 0.5, t_p.year.max() + 0.5, "cuts")
    coef_plot(a, t_p.year, t_p, color=ORANGE)
    title(a, "U18 conceptions: 5pp bigger % cut")
    fig.tight_layout()
    fig.savefig(OUT / "figure.png", dpi=220)


if __name__ == "__main__":
    main()
