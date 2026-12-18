# Opportunity Areas and early reading: a difference-in-differences study

ECOM191 project. Did the 2017 Opportunity Areas (OA) programme raise Year 1 phonics pass rates,
especially for free-school-meal (FSM) pupils?

- **Brief (one page):** [`brief/Opportunity_Areas_Phonics_Brief.docx`](brief/Opportunity_Areas_Phonics_Brief.docx)
- **Analysis:** [`analysis/opportunity_areas_attainment.py`](analysis/opportunity_areas_attainment.py), which runs event studies for Year 1 phonics and KS2
- **Data:** DfE Explore Education Statistics API, council level (`data/`)
- **Results:** `output/`, which holds `pooled_did.csv`, `event_study.csv`, `rates_by_group.csv` and the charts

## Design
The treated group is the six OAs that are whole councils: Blackpool, Bradford, Derby, Doncaster, Oldham and Stoke-on-Trent.
They are compared with 26 similar urban councils with high FSM shares, and separately with 130 other councils.
The model has council and year fixed effects, is weighted by pupils, uses standard errors clustered by council and takes 2016/17 as the base year.
Extra checks: randomisation inference using 500 random sets of six councils, and, for phonics, a trend-adjusted DiD.

## Headline (Year 1 phonics, against similar councils)
| Outcome | Pre-trend p | Early effect 2017/18–18/19 | Placebo-test p | Trend-adjusted |
|---|---|---|---|---|
| % passing, all pupils | 0.30 | +1.5pp | 0.13 | +0.3 (p 0.75) |
| % passing, FSM pupils | 0.23 | +2.2pp | 0.11 | +0.9 (p 0.59) |
| Gap between FSM pupils and others | 0.02 | −0.8pp | 0.30 | −0.6 (p 0.68) |

A small positive effect of about 0.5–1.5pp is plausible, but it cannot be distinguished from the catch-up
that was already under way before 2017. With only six treated councils, the smallest effect the design can detect is about 2.5pp.

## Reproduce
```
pip install pandas numpy statsmodels matplotlib
python3 analysis/opportunity_areas_attainment.py
```
The data files are cached in `data/`, so the script runs offline. Delete them to download fresh copies from the API.
