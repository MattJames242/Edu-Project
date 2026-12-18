"""Opportunity Areas and attainment: parallel trends and early results.

Policy: 12 Opportunity Areas (OAs) received extra DfE funding and support from
2017/18, with raising attainment (especially for disadvantaged pupils) and
early literacy among the main priorities. Six OAs are whole local authorities
and can be matched to LA data: Blackpool, Derby, Oldham, Bradford, Doncaster,
Stoke-on-Trent.

Outcomes (DfE Explore Education Statistics API, LA level, state-funded schools):
  KS2 (age 11), 2015/16 onwards (current tests start in 2016, so only TWO pre years):
    - % reaching the expected standard in reading, writing and maths (RWM)
    - average scaled score in reading, and in maths
  Year 1 phonics screening check (age 6), 2011/12 onwards (SIX pre years):
    - % reaching the expected standard, all pupils
    - % reaching it, FSM-eligible pupils
    - FSM gap (non-FSM minus FSM, pp)
  No tests in 2019/20 or 2020/21 (COVID).

Comparison groups:
  - Similar LAs: non-London unitary/metropolitan LAs in the top third of Year 1
    FSM share in 2014/15-2016/17
  - All other LAs (balanced panel)

Model: LA and year fixed effects, weighted by pupils, SEs clustered by LA.
Run:  python3 analysis/opportunity_areas_attainment.py
"""
from pathlib import Path
import gzip
import io
import urllib.request

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"
DATA.mkdir(exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

API = "https://api.education.gov.uk/statistics/v1/data-sets/{}/csv"
DS_KS2 = "c62e9901-7b35-7272-9fd1-30ab9a527e10"      # KS2 attainment by region and LA
DS_PHON = "b3bd9901-cc50-f670-a18a-9bdb566d37d2"     # phonics by region and LA

OA = {"E06000009": "Blackpool", "E06000015": "Derby", "E08000004": "Oldham",
      "E08000032": "Bradford", "E08000017": "Doncaster", "E06000021": "Stoke-on-Trent"}
# counties containing the six district-level OAs (dropped from comparisons)
OA_COUNTIES = {"E10000020", "E10000023", "E10000027", "E10000003", "E10000011",
               "E10000029", "E06000065", "E06000066"}
BASE = "2016/17"
POST_FIRST = "2017/18"


def fetch(ds, name):
    f = DATA / name
    if not f.exists():
        raw = urllib.request.urlopen(API.format(ds)).read()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        d = pd.read_csv(io.BytesIO(raw), dtype=str, low_memory=False)
        d = d[d.geographic_level == "Local authority"]
        d.to_csv(f, index=False, compression="gzip")
    return pd.read_csv(f, dtype=str, low_memory=False)


def num(s):
    return pd.to_numeric(s, errors="coerce")


def year(tp):
    return tp.str[:4] + "/" + tp.str[4:]


def build():
    k = fetch(DS_KS2, "ks2_la_raw.csv.gz")
    k = k[(k.sex == "Total") & (k.young_carer == "Total")]
    rows = []
    for subj, var, col in [("Reading, writing and maths", "ks2_rwm", "expected"),
                           ("Reading", "ks2_read_score", "score"),
                           ("Maths", "ks2_maths_score", "score")]:
        x = k[k.subject == subj].copy()
        n = num(x.eligible_pupil_count)
        if col == "expected":
            v = 100 * num(x.expected_standard_pupil_count) / n
        else:
            n = num(x.scaled_scores_eligible_pupil_count)
            v = num(x.scaled_scores_total) / n
        rows.append(pd.DataFrame({"code": x.new_la_code, "la": x.la_name,
                                  "year": year(x.time_period), "outcome": var,
                                  "value": v, "n": n}))
    p = fetch(DS_PHON, "phonics_la_raw.csv.gz")
    p = p[(p.year_group == "Year 1") & (p.sex == "Total") & (p.ethnicity_minor == "Total")
          & (p.first_language == "Total") & (p.sen_provision == "Total")
          & (p.disadvantage_status == "Total")]
    for fsm, var in [("Total", "phonics_all"), ("FSM eligible", "phonics_fsm"),
                     ("Not known to be FSM eligible", "phonics_nonfsm")]:
        x = p[p.fsm_status == fsm]
        n = num(x.eligible_pupil_count)
        rows.append(pd.DataFrame({"code": x.new_la_code, "la": x.la_name,
                                  "year": year(x.time_period), "outcome": var,
                                  "value": 100 * num(x.expected_standard_pupil_count) / n,
                                  "n": n}))
    d = pd.concat(rows).dropna(subset=["value", "n"])
    # FSM gap
    w = d[d.outcome.isin(["phonics_fsm", "phonics_nonfsm"])].pivot_table(
        index=["code", "la", "year"], columns="outcome", values=["value", "n"])
    gap = pd.DataFrame({"value": w[("value", "phonics_nonfsm")] - w[("value", "phonics_fsm")],
                        "n": w[("n", "phonics_fsm")]}).dropna().reset_index()
    gap["outcome"] = "phonics_gap"
    d = pd.concat([d, gap])
    d = d[~d.code.isin(OA_COUNTIES) & (d.code != "E09000001") & (d.code != "E06000053")]
    d.to_csv(DATA / "oa_attainment_panel.csv", index=False)

    # FSM share (Year 1, 2014/15-2016/17) for the matched comparison group
    fsm = p[p.time_period.isin(["201415", "201516", "201617"])]
    sh = (fsm[fsm.fsm_status == "FSM eligible"].groupby("new_la_code").eligible_pupil_count
          .apply(lambda s: num(s).sum()) /
          fsm[fsm.fsm_status == "Total"].groupby("new_la_code").eligible_pupil_count
          .apply(lambda s: num(s).sum()))
    urban = sh[sh.index.str[:3].isin(["E06", "E08"])]
    similar = set(urban[urban >= urban.quantile(2 / 3)].index) - set(OA)
    return d, similar


LABELS = {
    "ks2_rwm": "KS2: % expected standard in RWM",
    "ks2_read_score": "KS2: reading average scaled score",
    "ks2_maths_score": "KS2: maths average scaled score",
    "phonics_all": "Phonics (Y1): % expected standard, all",
    "phonics_fsm": "Phonics (Y1): % expected standard, FSM pupils",
    "phonics_gap": "Phonics (Y1): FSM gap (pp, lower = narrower)",
}


def event_study(d, outcome, control, similar):
    s = d[d.outcome == outcome].copy()
    s["treat"] = s.code.isin(OA).astype(int)
    if control == "Similar LAs":
        s = s[(s.treat == 1) | s.code.isin(similar)]
    years = sorted(s.year.unique())
    full = s.groupby("code").year.nunique()
    s = s[s.code.isin(full[full == len(years)].index)]      # balanced panel
    terms = []
    for y in years:
        if y != BASE:
            v = "ev_" + y.replace("/", "_")
            s[v] = ((s.year == y) & (s.treat == 1)).astype(int)
            terms.append((y, v))
    m = smf.wls("value ~ " + " + ".join(v for _, v in terms) + " + C(code) + C(year)",
                data=s, weights=s.n).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(s.code)[0]})
    rows = [{"year": BASE, "coef": 0.0, "lo": 0.0, "hi": 0.0}]
    for y, v in terms:
        b, se = m.params[v], m.bse[v]
        rows.append({"year": y, "coef": b, "lo": b - 1.96 * se, "hi": b + 1.96 * se})
    pre = [v for y, v in terms if y < BASE]
    pj = float(m.f_test(" = 0, ".join(pre) + " = 0").pvalue) if pre else np.nan
    # pooled DiD: early post (2017/18-2018/19) and later post (2021/22+)
    s["early"] = (s.year.isin(["2017/18", "2018/19"]) & (s.treat == 1)).astype(int)
    s["late"] = ((s.year >= "2021/22") & (s.treat == 1)).astype(int)
    m2 = smf.wls("value ~ early + late + C(code) + C(year)", data=s, weights=s.n).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(s.code)[0]})
    # trend-adjusted: OA-specific linear trend fitted on pre years (needs >2 pre years)
    tr_early = tr_late = tr_p = np.nan
    if len(pre) >= 3:
        yi = {y: i for i, y in enumerate(sorted(s.year.unique()))}
        s["t_oa"] = s.year.map(yi) * s.treat
        m3 = smf.wls("value ~ early + late + t_oa + C(code) + C(year)", data=s,
                     weights=s.n).fit(cov_type="cluster",
                                      cov_kwds={"groups": pd.factorize(s.code)[0]})
        tr_early, tr_late, tr_p = m3.params["early"], m3.params["late"], m3.pvalues["early"]
    # randomisation inference: 6 random comparison LAs as fake OAs (500 draws)
    rng = np.random.default_rng(1)
    pool = s[s.treat == 0].code.unique()
    ctrl = s[s.treat == 0].copy()
    fake = []
    for _ in range(500):
        pick = set(rng.choice(pool, 6, replace=False))
        c = ctrl.assign(ft=ctrl.code.isin(pick).astype(int))
        c["early"] = (c.year.isin(["2017/18", "2018/19"]) & (c.ft == 1)).astype(int)
        c["late"] = ((c.year >= "2021/22") & (c.ft == 1)).astype(int)
        f = smf.wls("value ~ early + late + C(code) + C(year)", data=c, weights=c.n).fit()
        fake.append((f.params["early"], f.params["late"]))
    fake = np.array(fake)
    ri_early = float(np.mean(np.abs(fake[:, 0]) >= abs(m2.params["early"])))
    ri_late = float(np.mean(np.abs(fake[:, 1]) >= abs(m2.params["late"])))
    e = pd.DataFrame(rows).sort_values("year").assign(outcome=outcome, control=control)
    did = {"outcome": outcome, "control": control, "pre_years": len(pre),
           "pretrend_joint_p": pj,
           "early_2018_19": m2.params["early"], "early_se": m2.bse["early"],
           "early_p": m2.pvalues["early"],
           "late_2022_26": m2.params["late"], "late_se": m2.bse["late"],
           "late_p": m2.pvalues["late"], "ri_p_early": ri_early, "ri_p_late": ri_late,
           "trend_adj_early": tr_early, "trend_adj_early_p": tr_p,
           "trend_adj_late": tr_late,
           "n_treated": s[s.treat == 1].code.nunique(),
           "n_control": s[s.treat == 0].code.nunique()}
    return e, did


def main():
    d, similar = build()
    es, dids = [], []
    for o in LABELS:
        for c in ["Similar LAs", "All other LAs"]:
            e, did = event_study(d, o, c, similar)
            es.append(e)
            dids.append(did)
    es = pd.concat(es)
    es.round(3).to_csv(OUT / "event_study.csv", index=False)
    dd = pd.DataFrame(dids)
    dd.round(3).to_csv(OUT / "pooled_did.csv", index=False)

    d["group"] = np.where(d.code.isin(OA), "Opportunity Areas (6)",
                          np.where(d.code.isin(similar), "Similar LAs", "Other LAs"))
    g = d.assign(wv=d.value * d.n).groupby(["outcome", "group", "year"])[["wv", "n"]].sum()
    g["value"] = g.wv / g.n
    g = g.reset_index()
    g.round(2).to_csv(OUT / "rates_by_group.csv", index=False)
    pd.set_option("display.width", 250)
    print(dd.round(3).to_string())
    print("Similar LAs:", sorted(d[d.code.isin(similar)].la.unique()))
    charts(g, es)


INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
COL = {"Opportunity Areas (6)": "#257de0", "Similar LAs": "#f47230", "Other LAs": "#9a9a9a"}


def style(ax):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8, length=0)


def axis_years(outcome):
    start = 2015 if outcome.startswith("ks2") else 2011
    return [f"{y}/{str(y + 1)[2:]}" for y in range(start, 2026)]


def charts(g, es):
    plt.rcParams["font.family"] = "DejaVu Sans"
    for kind, title in [("trends", "Attainment by group (pupil-weighted)"),
                        ("event", "Opportunity Areas minus comparison, relative to 2016/17 (95% CI)")]:
        fig, axes = plt.subplots(3, 2, figsize=(11, 10.5))
        for ax, o in zip(axes.T.flat, LABELS):
            style(ax)
            yrs = axis_years(o)
            xi = {y: i for i, y in enumerate(yrs)}
            ax.axvspan(xi[POST_FIRST] - 0.5, len(yrs) - 0.5, color="#f2f6fb", zorder=0)
            ax.axvspan(xi["2019/20"] - 0.5, xi["2020/21"] + 0.5, color="#f4f4f4", zorder=0)
            if kind == "trends":
                for grp, col in COL.items():
                    s = g[(g.outcome == o) & (g.group == grp)].sort_values("year")
                    for part in [s[s.year <= "2018/19"], s[s.year >= "2021/22"]]:
                        ax.plot([xi[y] for y in part.year], part.value, color=col, lw=2,
                                marker="o", ms=3)
            else:
                ax.axhline(0, color="#8a8a8a", lw=1)
                ptxt = []
                for c, col, off in [("Similar LAs", COL["Similar LAs"], -0.12),
                                    ("All other LAs", COL["Other LAs"], 0.12)]:
                    e = es[(es.outcome == o) & (es.control == c)]
                    x = np.array([xi[y] for y in e.year]) + off
                    ax.errorbar(x, e.coef, yerr=[e.coef - e.lo, e.hi - e.coef], fmt="o",
                                color=col, elinewidth=1.3, ms=4)
            ax.set_title(LABELS[o], loc="left", fontsize=9.5, fontweight="bold", color=INK)
            ax.set_xticks(range(len(yrs)))
            ax.set_xticklabels([y[2:] for y in yrs], fontsize=7, rotation=0)
            ax.set_xlim(-0.5, len(yrs) - 0.5)
            ax.text(xi[POST_FIRST] - 0.4, 0.98, "OAs", transform=ax.get_xaxis_transform(),
                    fontsize=7.5, color=COL["Opportunity Areas (6)"], va="top")
            ax.text(xi["2019/20"] - 0.4, 0.98, "no tests", transform=ax.get_xaxis_transform(),
                    fontsize=7, color=INK2, va="top")
        if kind == "trends":
            h = [plt.Line2D([], [], color=c, lw=2, marker="o") for c in COL.values()]
            fig.legend(h, list(COL), loc="lower center", ncol=3, frameon=False, fontsize=9)
        else:
            h = [plt.Line2D([], [], color=COL["Similar LAs"], marker="o", ls=""),
                 plt.Line2D([], [], color=COL["Other LAs"], marker="o", ls="")]
            fig.legend(h, ["vs similar LAs", "vs all other LAs"], loc="lower center",
                       ncol=2, frameon=False, fontsize=9)
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        fig.savefig(OUT / f"chart_{kind}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
