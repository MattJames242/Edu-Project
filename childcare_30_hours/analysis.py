"""30 hours free childcare: early implementer councils and school readiness.

Policy: working parents of 3-4 year olds in England became entitled to 30 (rather than
15) hours of free childcare per week from September 2017. Eight councils implemented
it a year early, from September 2016: York, Wigan, Staffordshire, Swindon, Portsmouth,
Northumberland, Newham and Hertfordshire.

Outcome: Early Years Foundation Stage Profile (end of Reception, age 5): % of children
reaching a 'good level of development' (GLD), and % at the expected level in
communication, language and literacy. DfE underlying data, council level, 2012/13 to
2018/19 (the EYFSP was reformed in 2021/22, so later years are not comparable).

Timing: the Reception class of 2017/18 was in its pre-school year in 2016/17, so it is the
first cohort exposed in early implementer areas only (one extra year of 30 hours). In
2018/19, early implementer children could have had 30 hours for two years against one
year elsewhere. Reference year: 2016/17.

Design: 8 treated vs ~140 other councils, council and year FE, weighted by children,
SEs clustered by council, plus randomisation inference (8 random councils).
Run: python3 childcare_30_hours/analysis.py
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
                        BLUE, ORANGE, GREY)

OUT = HERE / "output"
EI = ["York", "Wigan", "Staffordshire", "Swindon", "Portsmouth", "Northumberland",
      "Newham", "Hertfordshire"]
WINDOWS = ((0, 0), (1, 1))


def load():
    d = pd.read_csv(HERE / "data" / "eyfsp_gld_la_2013_2019.csv", dtype=str, encoding="latin1")
    d = d[(d.geographic_level == "Local Authority") & (d.gender == "Total")].copy()
    for c in ["number_of_children", "gld_percent", "comm_lang_lit_percent", "average_point_score"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["year"] = d.time_period.str[:4].astype(int)
    d["unit"] = d.old_la_code.str.strip()
    d["name"] = d.la_name.str.strip()
    d = d[~d.name.isin(["Isles of Scilly", "City of London"])]
    full = d.groupby("unit").year.nunique()
    d = d[d.unit.isin(full[full == 7].index)]
    assert set(EI) <= set(d.name), set(EI) - set(d.name)
    d["first"] = np.where(d.name.isin(EI), 2017, np.nan)
    d[["year", "unit", "name", "number_of_children", "gld_percent", "comm_lang_lit_percent",
       "average_point_score", "first"]].to_csv(HERE / "data" / "panel_eyfsp.csv", index=False)
    return d


def main():
    d = load()
    res, es = {}, {}
    for y in ["gld_percent", "comm_lang_lit_percent"]:
        t, p, _ = event_study(d, y, w="number_of_children")
        e = pooled(d, y, w="number_of_children", windows=WINDOWS)
        tr = pooled(d, y, w="number_of_children", windows=WINDOWS, trend=True)
        ri = placebo_p(d, y, 8, w="number_of_children", windows=WINDOWS, draws=400)
        es[y] = t
        t.to_csv(OUT / f"event_study_{y}.csv", index=False)
        res[y] = {"pretrend_p": p, "effect_2017_18": e[0][:2], "p_2017_18": e[0][2],
                  "ri_p_2017_18": ri[0], "effect_2018_19": e[1][:2], "p_2018_19": e[1][2],
                  "ri_p_2018_19": ri[1], "trend_adj_2017_18": tr[0][:2],
                  "trend_adj_p_2017_18": tr[0][2]}
    res["n_treated"], res["n_control"] = int(d[d["first"].notna()].unit.nunique()), int(
        d[d["first"].isna()].unit.nunique())
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))

    yrs = list(range(2012, 2019))
    lab = [f"{str(y)[2:]}/{str(y+1)[2:]}" for y in yrs]
    d["group"] = np.where(d["first"].notna(), "Early implementers (8)", "Other councils")
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.4))
    a = ax[0]; style(a)
    for grp, c in [("Early implementers (8)", BLUE), ("Other councils", GREY)]:
        s = d[d.group == grp].groupby("year").apply(
            lambda g: np.average(g.gld_percent, weights=g.number_of_children))
        a.plot(s.index, s.values, color=c, lw=2, marker="o", ms=3, label=grp)
    shade_post(a, 2016.5, 2018.5, "30 hrs early")
    a.axvline(2017.5, color="#8a8a8a", lw=1, ls="--")
    a.text(2017.55, 0.5, "national\nrollout", transform=a.get_xaxis_transform(), fontsize=6.5, color="#666666")
    a.legend(frameon=False, fontsize=7.5, loc="upper left")
    a.set_xticks(yrs); a.set_xticklabels(lab, fontsize=7)
    title(a, "Good level of development, %")
    for a, y, ttl in [(ax[1], "gld_percent", "Event study: GLD, pp"),
                      (ax[2], "comm_lang_lit_percent", "Event study: language & literacy")]:
        style(a)
        t = es[y]
        x = t.k + 2017
        shade_post(a, 2016.5, 2018.5, "30 hrs early")
        a.axvline(2017.5, color="#8a8a8a", lw=1, ls="--")
        coef_plot(a, x, t)
        a.set_xticks(yrs); a.set_xticklabels(lab, fontsize=7)
        title(a, ttl)
    fig.tight_layout()
    fig.savefig(OUT / "figure.png", dpi=220)


if __name__ == "__main__":
    main()
