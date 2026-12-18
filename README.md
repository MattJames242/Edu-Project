# ECOM191 policy evaluation ideas: difference-in-differences on UK education and health

Five candidate projects, each with a one-page Word brief, the analysis script, the source data and
the outputs. Each one covers the policy, why the outcome fits, parallel-trends checks, early results and weaknesses.

| Project | Brief | Headline | Verdict |
|---|---|---|---|
| Minimum unit pricing for alcohol (Scotland 2018, Wales 2020) | [`alcohol_mup/Alcohol_MUP_Brief.docx`](alcohol_mup/Alcohol_MUP_Brief.docx) | Scotland's alcohol deaths about 19% below controls in 2020–24; flat pre-trend from 2011; placebo p = 0.09 (the minimum possible). Wales −6%, not significant | Strongest health option |
| Public health grant cuts (2015/16–2019/20) | [`public_health_grant/Public_Health_Grant_Brief.docx`](public_health_grant/Public_Health_Grant_Brief.docx) | £/head cuts appear to raise drug deaths, but the dose is confounded with deprivation and the effect vanishes once deprivation trends are controlled for. The % cut is cleaner but shows no harm | Original but hard to make credible |
| Scottish Attainment Challenge (2015) | [`scottish_attainment_challenge/Scottish_Attainment_Challenge_Brief.docx`](scottish_attainment_challenge/Scottish_Attainment_Challenge_Brief.docx) | Higher passes +2pp in Challenge Authorities (placebo p = 0.003), but sensitive to pre-trends and the qualification reform; no gain for the most deprived pupils | Most promising education option |
| 30 hours childcare early implementers (2016) | [`childcare_30_hours/Childcare_30_Hours_Brief.docx`](childcare_30_hours/Childcare_30_Hours_Brief.docx) | No effect on school readiness; early implementers' lead was already shrinking | Treatment too diluted |
| Opportunity Areas and Year 1 phonics (2017) | [`opportunity_areas_phonics/brief/Opportunity_Areas_Phonics_Brief.docx`](opportunity_areas_phonics/brief/Opportunity_Areas_Phonics_Brief.docx) | Small positive point estimates (+0.5–1.5pp), not distinguishable from earlier convergence | Honest null result |

## Layout
Each project folder holds:
- `analysis.py`: the event study, pooled DiD, placebo and robustness checks, and the chart.
- `data/`: the source files (DfE, ONS, Scottish Government, DHSC, OHID Fingertips) and the cleaned panel.
- `output/`: `results.json`, the event-study CSVs and `figure.png`.
- `brief_spec.json`: the text of the brief. `common/make_brief.js` turns it into the Word file.

`common/did.py` holds the shared code: event studies (binary, staggered and continuous dose), pooled DiD, randomisation inference and chart style.

## Reproduce
```
pip install pandas numpy statsmodels matplotlib openpyxl
python3 alcohol_mup/analysis.py                         # likewise for the other folders
node common/make_brief.js alcohol_mup/brief_spec.json   # needs: npm install docx
```

## Data sources
- ONS, *Alcohol-specific deaths in the UK* (2024 registrations)
- DHSC, public health grant allocations 2016/17 and 2019/20 (gov.uk)
- OHID Fingertips: smoking prevalence (92443), under-18 conceptions (20401), drug misuse deaths (92432), IMD 2019 (93553)
- Scottish Government, *Summary Statistics for Attainment and Initial Leaver Destinations* (2026 supplementary tables)
- DfE, Early Years Foundation Stage Profile underlying data 2013–2019; KS2 and phonics via the Explore Education Statistics API
