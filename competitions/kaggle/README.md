# Kaggle Competition

**Status: waiting for the club to announce the details.** When they do, fill this in:

| Item | Value |
|---|---|
| Competition link | |
| Task (regression / classification / ...) | |
| Metric used for the leaderboard | |
| Deadline | |
| Allowed libraries | |
| Daily submission limit | |

## How Kaggle works (quick guide)
1. Sign in at kaggle.com, open the competition link, click **Join / Accept rules**.
2. Data is on the **Data** tab: `train.csv` (has answers), `test.csv` (no answers), `sample_submission.csv` (the format to submit).
3. Work in a **Kaggle Notebook** (free, runs in the browser) or locally in `notebooks/`.
4. Predict on `test.csv`, save a CSV in the sample-submission format, then **Submit Predictions**.
5. The public leaderboard scores only part of the test set. The final ranking uses the hidden rest.
   So don't overfit to the public score; trust your own validation.

## Rules from the brief
- The required algorithms must again be **from scratch**. Use your own `mlscratch` library inside Kaggle:
  - turn on *Internet* in the notebook settings and run `!pip install git+https://github.com/arnavp-iit/ml-from-scratch.git` (repo must be public), **or**
  - upload `src/mlscratch/` as a private Kaggle *Dataset* and `sys.path.append('/kaggle/input/<dataset-name>')`.
- Exact library rules will be in the competition itself.

## Workflow

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    EDA["01 EDA<br/>understand the data"] --> VAL["Fix a validation<br/>strategy"] --> BASE["02 Baseline<br/>simplest model"]
    BASE --> EXP["03+ Experiments<br/>one change at a time"]
    EXP --> LOG["📒 experiment_log.md<br/>every run, kept or not"]
    LOG --> EXP
    EXP --> SUB["Submit best<br/>by validation score"]
    SUB --> REP["📝 reports/kaggle-report.md"]
```

## Folder layout
- `data/`: competition CSVs (git-ignored, never committed)
- `notebooks/`: `01_eda.ipynb`, `02_baseline.ipynb`, `03_<idea>.ipynb`, …
- `experiment_log.md`: **one row per experiment, including failures** (the report needs this)
- Final report: [`reports/kaggle-report.md`](../../reports/kaggle-report.md)

Download the data with the Kaggle CLI (`uv tool install kaggle`, then put your API token in
`~/.kaggle/kaggle.json`, which is git-ignored) or manually from the competition's Data tab.
