"""Shared difference-in-differences helpers: event studies, pooled DiD,
randomisation inference and chart styling.

All models: unit and year fixed effects, optional weights, SEs clustered by unit.
Years are integers (the first calendar year of an academic year, e.g. 2016 = 2016/17).
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#9a9a9a", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams["font.family"] = "DejaVu Sans"


def _fit(formula, d, w=None, cluster=True):
    kw = {}
    if cluster:
        kw = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["unit"])[0]})
    if w is None:
        return smf.ols(formula, data=d).fit(**kw)
    return smf.wls(formula, data=d, weights=d[w]).fit(**kw)


def _name(k):
    return ("m" if k < 0 else "p") + str(abs(int(k)))


def event_study(d, y, w=None, ref=-1, lo=None, hi=None, cluster=True):
    """Binary (possibly staggered) treatment.

    d needs columns unit, year, first (first treated year, NaN for never treated).
    Returns (coef table by event time, joint pre-trend p, model)."""
    d = d.dropna(subset=[y]).copy()
    rel = d["year"] - d["first"]
    if lo is not None:
        rel = rel.clip(lower=lo)
    if hi is not None:
        rel = rel.clip(upper=hi)
    ks = sorted(k for k in rel.dropna().unique() if k != ref)
    terms = []
    for k in ks:
        v = "e_" + _name(k)
        d[v] = (rel == k).astype(int)
        terms.append((k, v))
    m = _fit(f"{y} ~ " + " + ".join(v for _, v in terms) + " + C(unit) + C(year)", d, w, cluster)
    rows = [{"k": ref, "coef": 0.0, "se": 0.0}]
    rows += [{"k": k, "coef": m.params[v], "se": m.bse[v]} for k, v in terms]
    t = pd.DataFrame(rows).sort_values("k")
    t["lo"], t["hi"] = t.coef - 1.96 * t.se, t.coef + 1.96 * t.se
    pre = [v for k, v in terms if k < ref]
    p = float(m.f_test(" = 0, ".join(pre) + " = 0").pvalue) if pre else np.nan
    return t, p, m


def pooled(d, y, w=None, windows=((0, 99),), cluster=True, trend=False):
    """Pooled DiD: one coefficient per post window of event time (inclusive bounds).
    trend=True adds a treated-group linear trend (identified from pre years)."""
    d = d.dropna(subset=[y]).copy()
    rel = d["year"] - d["first"]
    names = []
    for i, (a, b) in enumerate(windows):
        v = f"post{i}"
        d[v] = ((rel >= a) & (rel <= b)).astype(int)
        names.append(v)
    f = f"{y} ~ " + " + ".join(names) + " + C(unit) + C(year)"
    if trend:
        d["tr"] = d["first"].notna() * (d["year"] - d["year"].min())
        f += " + tr"
    m = _fit(f, d, w, cluster)
    return [(m.params[v], m.bse[v], m.pvalues[v]) for v in names]


def placebo_p(d, y, n_treat, w=None, windows=((0, 99),), draws=400, seed=1, first=None):
    """Randomisation inference: assign the treatment timing to n_treat random
    never-treated units; share of |placebo estimate| >= |actual|."""
    actual = pooled(d, y, w, windows, cluster=False)
    ctrl = d[d["first"].isna()].copy()
    units = ctrl.unit.unique()
    firsts = first if first is not None else [d.loc[d["first"].notna(), "first"].min()] * n_treat
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        pick = rng.choice(units, n_treat, replace=False)
        c = ctrl.copy()
        c["first"] = c.unit.map(dict(zip(pick, firsts)))
        out.append([e[0] for e in pooled(c, y, w, windows, cluster=False)])
    out = np.array(out)
    return [float(np.mean(np.abs(out[:, i]) >= abs(a[0]))) for i, a in enumerate(actual)]


def dose_event_study(d, y, dose, ref, w=None, cluster=True, extra=""):
    """Continuous treatment: dose x year interactions relative to ref year."""
    d = d.dropna(subset=[y, dose]).copy()
    terms = []
    for t in sorted(d.year.unique()):
        if t != ref:
            v = f"d_{int(t)}"
            d[v] = d[dose] * (d.year == t)
            terms.append((t, v))
    m = _fit(f"{y} ~ " + " + ".join(v for _, v in terms) + " + C(unit) + C(year)" + extra, d, w, cluster)
    rows = [{"year": ref, "coef": 0.0, "se": 0.0}]
    rows += [{"year": t, "coef": m.params[v], "se": m.bse[v]} for t, v in terms]
    tb = pd.DataFrame(rows).sort_values("year")
    tb["lo"], tb["hi"] = tb.coef - 1.96 * tb.se, tb.coef + 1.96 * tb.se
    pre = [v for t, v in terms if t < ref]
    p = float(m.f_test(" = 0, ".join(pre) + " = 0").pvalue) if pre else np.nan
    return tb, p


def style(ax, ygrid=True):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=7.5, length=0)


def title(ax, t):
    ax.set_title(t, loc="left", fontsize=9, fontweight="bold", color=INK)


def shade_post(ax, x0, x1, label="policy", gap=None):
    ax.axvspan(x0, x1, color="#eaf1fb", zorder=0)
    ax.text(x0 + 0.15, 0.03, label, transform=ax.get_xaxis_transform(), fontsize=7, color=BLUE)
    if gap:
        ax.axvspan(gap[0], gap[1], color="#e6e6e6", zorder=0)


def coef_plot(ax, x, t, color=BLUE, offset=0.0, label=None):
    ax.axhline(0, color="#8a8a8a", lw=1)
    ax.errorbar(np.asarray(x) + offset, t.coef, yerr=[t.coef - t.lo, t.hi - t.coef], fmt="o",
                color=color, elinewidth=1.3, ms=3.5, label=label)
