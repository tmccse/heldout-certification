# Held-out certification of class-identifying features

Code and results for:

> T. M. Chowdhury and A. R. M. Kamal, "Held-Out Certification of Class-Identifying Features: A General Filtering Framework for RNA-Seq Feature Selection." Manuscript in preparation.

A classifier can be accurate although few of its features identify a class one by one. The **certificate** tests each candidate feature on samples that were not used to choose it: a feature is reported for a class only if clearly more than 40% of the class lies beyond the 95th percentile of *every* other class. A class without such a feature gets none. **CertTuple** is a search for contrasts of two to four genes designed for this certificate.

## Use the certificate with your own method

[`certificate.py`](certificate.py) needs only NumPy and SciPy.

```python
from certificate import split_halves, certify

screen = split_halves(y, seed=2026)            # True = screening half, split within each class
# choose and rank candidate features on X[screen], y[screen] only, with any method
genes = my_method(X[screen], y[screen], "LUAD")          # column numbers, best first
result = certify(X[~screen][:, genes], y[~screen], target="LUAD")
[genes[i] for i in result.panel]               # certified features; an empty list means that the class abstains
```

A feature that is *low* in the class enters with a negative sign. For features made of several genes, give the genes of each feature in `groups`, so that no gene is used twice in a panel. **If other classes are small** (fewer than about 100 certification samples), use `confidence=0.95, tolerance=True`: simulations showed that the default rule is then too lenient.

`python -m pytest tests` checks this module against the code that produced the published results.

## Contents

| File | Content |
| --- | --- |
| `certificate.py`, `tests/` | the certificate as a module, and its tests |
| `N01` to `N33` | the analyses in 14 notebooks, without outputs |
| `common.py`, `cell_log.py` | functions shared by the notebooks; running times and logs |
| `simulation.py`, `results/simulation/` | the simulation and its results |
| `figures.py`, `figures/`, `logs/` | the figures, and the printed output of N30 to N33 from which they are drawn |
| `results/N33/certtuple_features_all_cohorts.csv` | all 159 CertTuple features with their outcomes in every cohort |
| `data/annotation/` | gene biotypes and duplicate-gene flags (Ensembl 116) used by the gene filters |
| `tools/collect_results.py` | copies the result tables of a finished run into this folder |

## Where each result comes from

| In the paper | Source |
| --- | --- |
| Table 2 (tumors per class and panel size) | N02, N16, N20, N30 |
| Table 4, Figures 2 and 3 (methods as commonly used; thresholds) | N15, N16, N18, N20, N29, N30 |
| Table 5, Figure 4 (the certificate with seven methods) | N31 |
| Figure 5 (reliability against coverage) | N33 |
| Table 6, Figure 6 (equal numbers of candidates) | N33 |
| Table 7 (ablation) | N32 |
| Tables 8, A1 and A2 (features and classes) | N30, N33, `certtuple_features_all_cohorts.csv` |
| Table 9 (simulation) | `simulation.py` |
| Table 10 (stricter error control) | N31, N33 |
| Table 11 (non-RNA datasets) | N21 (letters), N22 and N23 (crops), N24, N26 and N28 (network traffic) |

Tables 1 and 3 hold no computed results, and Figure 1 is an illustration with invented values. The files in `figures/` keep the names used in the LaTeX source: `fig3`, `fig4`, `fig2`, `fig6` and `fig5` are Figures 2 to 6.

## Notebooks

Start Jupyter in this folder and run the notebooks in the order of this table; each reads what earlier ones saved. Downloads come from public sources without an account.

| Notebook | What it does | Needs |
| --- | --- | --- |
| **Data** | | |
| N01_N02 | TCGA: download from the GDC; cohort, gene categories, quality rules, held-out test set | internet |
| N03 | CPTAC: download and class labels | N02, internet |
| **CertTuple and the comparison methods** | | |
| N15_N32 | development: gene filters, settings and ablation in held-out hospitals; ablation on the final gene set | N02, internet |
| N16 | freezes CertTuple and the simple comparison methods; one evaluation in CPTAC and the TCGA test set | N03, N15 |
| N18 | multiclassPairs, LASSO stability selection and Boruta | N16, R |
| N19_N20 | second external cohort: other GDC projects | N18, internet |
| N29 | comparison with OVESEG | N20, R |
| N30 | corrected kidney labels in CPTAC; thresholds, precision, reference classes | N29, internet |
| **The certificate** | | |
| N31 | the certificate with seven other methods | N30, R |
| N33 | equal numbers of candidates, stricter error control, stability, running time | N31, R |
| **Other types of data** | | |
| N21 | spoken letters (ISOLET), with a check of which letters can be separated at all | N18, R, internet |
| N22_N23 | crops from satellite data (EuroCropsML), with the same check | N18, R, internet |
| N24_N26 | network traffic (CESNET-TLS-Year22), development days | internet; fetches only the needed days of a large archive |
| N27_N28 | an extension with AND rules, not confirmed on new data and not part of the method; also holds the one test of CertTuple on later network traffic and on crops in Portugal | N16, N21, N23, N26 |

A notebook with two numbers has two parts. Each part keeps its own results folder (`results/N15/`, `results/N32/`), and the second part starts with an empty memory. Within a group, run the notebooks from top to bottom.

**Order of the work.** Numbers that are missing belong to earlier versions of the method, based on single genes and on gene pairs, to pilots and checks, and to a drawing notebook replaced by `figures.py`. The earlier versions had been evaluated on CPTAC and the TCGA test set before CertTuple was developed; no setting was chosen from those results. CertTuple was frozen in N16. The cohort of N20 was first opened after that, when all methods except OVESEG were frozen. N29 to N33 and the simulation were added later, on cohorts already open. N16 and N18 use the first version of the CPTAC cohort, in which 213 clear cell kidney tumors had no label; **the CPTAC results of the paper are those of N30 to N33.**

**The files of N16.** The folder `results/N16` was deleted by accident after the final test and recreated by running the same notebook again. We compared the refitted model with the saved output of the first run: the CertTuple panels of all classes are identical, and so are the numbers of tested and certified contrasts and the panel sizes of all methods in every class. The file fingerprint differs because the file also stores the date (first freeze `ab8650ea…1fa04`, refitted `b22282bc…815c6`). The refit was made before the cohort of N20 was opened.

## Columns of `certtuple_features_all_cohorts.csv`

| Column | Meaning |
| --- | --- |
| `cohort`, `class`, `rank`, `contrast` | cohort, TCGA study abbreviation, position in the panel, genes ("A + B minus C": mean of A and B minus C, on log2(TPM + 1)) |
| `n` | tumors of the class in the cohort |
| `prevalence`, `prev_low`, `prev_high` | share of the class beyond the 95th percentile of every other class, with 95% interval |
| `hardest` | the class that limits the prevalence |
| `min_auc` | smallest AUC against any other class |
| `sensitivity`, `worst_fpr`, `worst_class`, `mean_fpr`, `ppv`, `npv` | performance at the fixed cut-off learned in the development set; false positive rate in the worst class and on average |
| `rep_prev`, `rep_auc`, `rep_cut` | replicated by prevalence of at least 0.4 (the main outcome), by AUC of at least 0.80, and at the fixed cut-off |

## Set-up

```bash
pip install -r requirements.txt
conda create -n mcp -c conda-forge -c bioconda r-base=4.5 r-multiclasspairs bioconductor-switchbox
export RSCRIPT_MCP=/path/to/envs/mcp/bin/Rscript      # multiclassPairs
export RSCRIPT_OVE=/path/to/envs/ove/bin/Rscript      # OVESEG; Cell 1A of N29 installs it with micromamba under $MM_ROOT
```

The notebooks were run on Linux with 45 cores and about 400 GB of memory; set `N_JOBS` and `R_CORES` in Cell 1 for a smaller machine. N33 took about 11 GB. CertTuple itself needs 6 to 10 seconds per class on one core.

## Data and license

TCGA, CPTAC and the other cohorts are open-access data of the [NCI Genomic Data Commons](https://portal.gdc.cancer.gov); the other datasets come from the UCI Machine Learning Repository and Zenodo. Their own terms apply. The code is under the MIT license.
