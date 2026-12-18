"""Minimum unit pricing (MUP) for alcohol and alcohol-specific deaths.

Policy: 50p minimum price per unit of alcohol in Scotland from 1 May 2018 and in
Wales from 2 March 2020. England and Northern Ireland have no MUP.

Data: ONS 'Alcohol-specific deaths in the UK' (2024 registrations): age-standardised
death rates per 100,000 (persons), 2001-2024, for the 9 English regions,
Wales, Scotland and Northern Ireland.

Design: synthetic-control-style DiD with one treated nation at a time and the 10
never-treated units (9 English regions + NI) as controls. Outcome in logs, so
effects read as approximate % changes. Year and unit fixed effects. Inference:
placebo-in-space (pretend each control unit was treated) because there is only one
treated unit.
Run: python3 alcohol_mup/analysis.py
"""
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.did import (event_study, pooled, style, title, shade_post, coef_plot,
                        BLUE, ORANGE, GREY, GREEN, INK2)

OUT = HERE / "output"
X = HERE / "data" / "ons_alcohol_specific_deaths_2024.xlsx"


def load():
    rows = []
    for sheet, name in [("Table_3", "Wales"), ("Table_4", "Scotland"), ("Table_5", "Northern Ireland")]:
        d = pd.read_excel(X, sheet, header=4)
        d = d.iloc[:, [2, 3, 4]]
        d.columns = ["year", "deaths", "rate"]
        d["unit"] = name
        rows.append(d)
    r = pd.read_excel(X, "Table_6", header=4)
    r = r.iloc[:, [0, 1, 3, 4, 5]]
    r.columns = ["year", "sex", "unit", "deaths", "rate"]
    r = r[r.sex == "Persons"].drop(columns="sex")
    rows.append(r)
    d = pd.concat(rows)
    d["year"] = pd.to_numeric(d.year, errors="coerce")
    d["rate"] = pd.to_numeric(d.rate, errors="coerce")
    d = d.dropna(subset=["year", "rate"])
    d["year"] = d.year.astype(int)
    d["log_rate"] = np.log(d.rate)
    d.to_csv(HERE / "data" / "panel_alcohol_deaths.csv", index=False)
    return d


START = 2011   # main window: Scotland's 2001-2011 convergence is excluded (see full-window check)


def analyse(d, treated, first, other, windows, start=START):
    s = d[(d.unit != other) & (d.year >= start)].copy()
    s["first"] = np.where(s.unit == treated, first, np.nan)
    t, p, _ = event_study(s, "log_rate", cluster=False)
    est = pooled(s, "log_rate", windows=windows, cluster=False)
    # placebo in space: each control unit as fake treated
    ctrl = s[s.unit != treated]
    plac = []
    for u in ctrl.unit.unique():
        c = ctrl.copy()
        c["first"] = np.where(c.unit == u, first, np.nan)
        plac.append([e[0] for e in pooled(c, "log_rate", windows=windows, cluster=False)])
    plac = np.array(plac)
    # rank-based p: share of units (incl. actual) with |effect| >= actual
    ps = [(1 + np.sum(np.abs(plac[:, i]) >= abs(e[0]))) / (1 + len(plac)) for i, e in enumerate(est)]
    # pre-period RMS of leads, as a fit check vs placebos
    return t, p, est, ps, plac


def main():
    d = load()
    res = {}
    sc_t, sc_p, sc_e, sc_ps, sc_pl = analyse(d, "Scotland", 2018, "Wales", ((0, 1), (2, 6)))
    wa_t, wa_p, wa_e, wa_ps, wa_pl = analyse(d, "Wales", 2020, "Scotland", ((0, 4),))
    full = analyse(d, "Scotland", 2018, "Wales", ((0, 1), (2, 6)), start=2001)
    res["scotland_full_window_2001"] = {"pretrend_p": full[1], "effect_2018_19_log": full[2][0][0],
                                        "effect_2020_24_log": full[2][1][0]}
    res["scotland"] = {"pretrend_p": sc_p,
                       "effect_2018_19_log": sc_e[0][0], "placebo_p_2018_19": sc_ps[0],
                       "effect_2020_24_log": sc_e[1][0], "placebo_p_2020_24": sc_ps[1],
                       "placebo_2018_19_range": [float(sc_pl[:, 0].min()), float(sc_pl[:, 0].max())]}
    res["wales"] = {"pretrend_p": wa_p, "effect_2020_24_log": wa_e[0][0], "placebo_p": wa_ps[0],
                    "placebo_range": [float(wa_pl[:, 0].min()), float(wa_pl[:, 0].max())]}
    sc_t.assign(nation="Scotland").to_csv(OUT / "event_study_scotland.csv", index=False)
    wa_t.assign(nation="Wales").to_csv(OUT / "event_study_wales.csv", index=False)
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))

    # group means
    eng = d[d.unit.str.match(r"North|York|East|West|London|South")]
    g = pd.concat([d[d.unit.isin(["Scotland", "Wales", "Northern Ireland"])],
                   eng.groupby("year", as_index=False).rate.mean().assign(unit="England (regional mean)")])
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    a = ax[0]; style(a)
    shade_post(a, 2017.5, 2024.5, "MUP Scotland")
    a.axvline(2019.5, color=GREEN, lw=1, ls="--")
    a.text(2019.6, 0.93, "MUP Wales", transform=a.get_xaxis_transform(), fontsize=7, color=GREEN)
    for u, c in [("Scotland", BLUE), ("Wales", GREEN), ("Northern Ireland", ORANGE), ("England (regional mean)", GREY)]:
        s = g[g.unit == u].sort_values("year")
        a.plot(s.year, s.rate, color=c, lw=2, label=u)
    a.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 0.08), ncol=2)
    a.set_ylim(0, 30)
    title(a, "Alcohol deaths per 100,000")
    for a, t, first, name, col in [(ax[1], sc_t, 2018, "Scotland", BLUE), (ax[2], wa_t, 2020, "Wales", GREEN)]:
        style(a)
        x = t.k + first
        shade_post(a, first - 0.5, x.max() + 0.5, "MUP")
        coef_plot(a, x, t.assign(coef=100 * t.coef, lo=100 * t.lo, hi=100 * t.hi), color=col)
        title(a, f"{name} vs controls, %")
        a.set_xlim(START - 0.7, 2024.7)
        a.set_xticks(range(2012, 2025, 4))
    fig.tight_layout()
    fig.savefig(OUT / "figure.png", dpi=220)


if __name__ == "__main__":
    main()
