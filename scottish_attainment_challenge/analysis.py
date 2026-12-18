"""Scottish Attainment Challenge (SAC) and school-leaver attainment.

Policy: from 2015-16 the Scottish Government gave extra funding to 'Challenge
Authorities' with the highest concentrations of deprivation, to close the
poverty-related attainment gap. First seven (2015-16): Glasgow, Dundee, Inverclyde,
West Dunbartonshire, North Ayrshire, Clackmannanshire, North Lanarkshire.
Added in 2016-17: East Ayrshire, Renfrewshire. All 32 councils got Pupil Equity
Funding from 2017-18, and from 2022-23 SAC funding was spread to all councils.

Data: Scottish Government 'Summary Statistics for Attainment and Initial Leaver
Destinations' 2026 supplementary tables, council level, leavers 2009-10 to 2024-25.
  - Table 13: % of leavers with 1+ qualification at SCQF Level 5 / Level 6 (National
    Qualifications measure), 2009-10 onwards
  - Table N2.2a: the same for the most deprived SIMD quintile (2012-13 onwards only)
  - Table L2.1: % of leavers in a positive initial destination

Design: staggered event study (9 treated vs 23 never-treated councils), council
and year FE, weighted by leavers, SEs clustered by council; randomisation inference
(9 random councils with the same timing). Year = first year of the school year.
Run: python3 scottish_attainment_challenge/analysis.py
"""
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.did import (event_study, pooled, placebo_p, style, title, shade_post, coef_plot,
                        BLUE, ORANGE, GREY, GREEN)

OUT = HERE / "output"
X = HERE / "data" / "ssaild_2026_supplementary_tables.xlsx"
FIRST = {"Glasgow City": 2015, "Dundee City": 2015, "Inverclyde": 2015,
         "West Dunbartonshire": 2015, "North Ayrshire": 2015, "Clackmannanshire": 2015,
         "North Lanarkshire": 2015, "East Ayrshire": 2016, "Renfrewshire": 2016}
WINDOWS = ((0, 3), (4, 5), (6, 9))   # 2015-16..2018-19 | COVID exam years | 2021-22 on


def load():
    a = pd.read_excel(X, "N2.2a_N2.2b", header=None, skiprows=7).iloc[:, :10]
    a.columns = ["yr", "code", "la", "simd", "n", "l3", "l4", "l5", "l6", "l7"]
    a = a[a.la != "Scotland"]
    for c in ["n", "l5", "l6"]:
        a[c] = pd.to_numeric(a[c], errors="coerce")
    # all leavers from Table 13 (2009-10 onwards); SIMD split only exists from 2012-13
    t13 = pd.read_excel(X, "Table_13", header=None, skiprows=6).iloc[:, [0, 2, 3, 6, 7]]
    t13.columns = ["yr", "la", "n", "p5", "p6"]
    t13 = t13[t13.la != "Scotland"]
    for c in ["n", "p5", "p6"]:
        t13[c] = pd.to_numeric(t13[c], errors="coerce")
    t13["l5"], t13["l6"] = t13.p5 * t13.n / 100, t13.p6 * t13.n / 100
    tot = t13[["yr", "la", "n", "l5", "l6"]]
    q1 = a[a.simd.astype(str).str.startswith("0-20")][["yr", "la", "n", "l5"]].rename(
        columns={"n": "n_q1", "l5": "l5_q1n"})
    d = tot.merge(q1, on=["yr", "la"], how="left")
    d["pct_l5"] = 100 * d.l5 / d.n
    d["pct_l6"] = 100 * d.l6 / d.n
    d["pct_l5_q1"] = 100 * d.l5_q1n / d.n_q1
    pos = pd.read_excel(X, "L2.1", header=None, skiprows=6).iloc[:, :5]
    pos.columns = ["yr", "code", "la", "n_dest", "pct_positive"]
    pos["pct_positive"] = pd.to_numeric(pos.pct_positive, errors="coerce")
    d = d.merge(pos[["yr", "la", "pct_positive"]], on=["yr", "la"], how="left")
    d["year"] = d.yr.str[:4].astype(int)
    d = d.rename(columns={"la": "unit"})
    d["first"] = d.unit.map(FIRST)
    d.drop(columns=["yr"]).to_csv(HERE / "data" / "panel_leavers.csv", index=False)
    return d


OUTCOMES = {"pct_l5": ("n", "Leavers with 1+ pass at SCQF Level 5 (National 5), %"),
            "pct_l6": ("n", "Leavers with 1+ pass at SCQF Level 6 (Higher), %"),
            "pct_l5_q1": ("n_q1", "Most deprived 20%: 1+ pass at Level 5, %"),
            "pct_positive": ("n", "Leavers in a positive destination, %")}


def main():
    d = load()
    res, es = {}, {}
    for y, (w, lab) in OUTCOMES.items():
        s = d.dropna(subset=[y, w])
        s = s[s[w] > 0]
        t, p, _ = event_study(s, y, w=w)
        e = pooled(s, y, w=w, windows=WINDOWS)
        tr = pooled(s, y, w=w, windows=WINDOWS, trend=True)
        ri = placebo_p(s, y, 9, w=w, windows=WINDOWS, draws=300,
                       first=[2015] * 7 + [2016] * 2)
        s12 = s[s.year >= 2012]
        _, p12, _ = event_study(s12, y, w=w)
        e12 = pooled(s12, y, w=w, windows=WINDOWS)
        es[y] = t
        t.to_csv(OUT / f"event_study_{y}.csv", index=False)
        res[y] = {"pretrend_p": p,
                  "post_2015_18": e[0][:2], "p_2015_18": e[0][2], "ri_p_2015_18": ri[0],
                  "covid_years": e[1][:2], "post_2021_on": e[2][:2], "p_2021_on": e[2][2],
                  "ri_p_2021_on": ri[2],
                  "from2012_pretrend_p": p12, "from2012_post_2015_18": e12[0][:2],
                  "from2012_p_2015_18": e12[0][2],
                  "trend_adj_2015_18": tr[0][:2], "trend_adj_p_2015_18": tr[0][2]}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))

    d["group"] = np.where(d["first"].notna(), "Challenge Authorities (9)", "Other councils (23)")
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.4))
    a = ax[0]; style(a)
    for grp, c in [("Challenge Authorities (9)", BLUE), ("Other councils (23)", GREY)]:
        s = d[d.group == grp].groupby("year").apply(
            lambda g: pd.Series({"l6": 100 * g.l6.sum() / g.n.sum(),
                                 "q1": 100 * g.l5_q1n.sum() / g.n_q1.sum()}))
        short = "Challenge" if grp.startswith("Ch") else "Other"
        a.plot(s.index, s.l6, color=c, lw=2, label=f"{short}: Level 6, all")
        a.plot(s.index, s.q1, color=c, lw=2, ls="--", label=f"{short}: Level 5, most deprived")
    shade_post(a, 2014.5, 2024.5, "SAC", gap=(2018.5, 2020.5))
    h, l = a.get_legend_handles_labels()
    a.set_xticks(range(2010, 2025, 4)); a.set_xticklabels([f"{y}/{str(y+1)[2:]}" for y in range(2010, 2025, 4)])
    title(a, "Leaver attainment, %")
    for a, y in zip(ax[1:], ["pct_l6", "pct_l5_q1"]):
        style(a)
        t = es[y]
        shade_post(a, -0.5, t.k.max() + 0.5, "SAC", gap=(3.5, 5.5))
        coef_plot(a, t.k, t)
        a.set_xticks(range(int(t.k.min()), int(t.k.max()) + 1, 2))
        a.set_xlabel("Years since joining SAC", fontsize=7.5, color="#666666")
        title(a, {"pct_l6": "Level 6 (Higher), pp",
                  "pct_l5_q1": "Level 5, most deprived 20%, pp"}[y])
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "figure.png", dpi=220)


if __name__ == "__main__":
    main()
