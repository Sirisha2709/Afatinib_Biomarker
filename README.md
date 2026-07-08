# Afatinib IC50 Biomarker Discovery

Identifies gene expression (RNA) and copy number (CNA) features that predict
Afatinib drug sensitivity across a panel of cancer cell lines, using Lasso
regression for feature selection.

## Motivation

Afatinib is an EGFR/HER2 (ERBB2)-targeted therapy. This project asks: which
genomic and transcriptomic features best predict a cell line's sensitivity
to Afatinib, and do the top predictive features recover known,
biologically-validated drug-target biology?

## Method

1. **Data loading** — RNA expression z-scores, copy number alteration (CNA)
   calls, and drug IC50 values are loaded from CCLE (Broad, 2019).
2. **Missing data handling** — features with >20% missingness are dropped;
   remaining gaps are imputed via median (if minimal) or KNN imputation.
3. **Response transformation** — Afatinib IC50 values are log-transformed
   (`log1p`) to stabilize variance and reduce the influence of extreme
   values.
4. **Cell line alignment** — RNA, CNA, and drug response data are restricted
   to the cell lines common to all three sources; duplicate entries are
   dropped.
5. **Two feature sets are modeled separately:**
   - **Full feature set**: all RNA genes + all CNA features (~10,000+
     features).
   - **Variance-filtered feature set**: only the top 5,000 most-variable
     RNA genes + all CNA features, intended to reduce noise from
     low-variance, uninformative genes.
6. **Modeling** — Lasso regression (with built-in cross-validated alpha
   selection via `LassoCV`) is used for both feature sets, since Lasso's
   L1 penalty performs automatic feature selection, well suited to
   high-dimensional, sparse biomarker discovery.
7. **Evaluation** — train/test R² is reported for both models. The
   variance-filtered model is additionally evaluated with an external
   5-fold cross-validation (`cross_val_score`) to check how well it
   generalizes beyond a single train/test split.

## Key Result

The variance-filtered model's top selected features included **ERBB2,
GRB7, and MIR4728** — three genes co-located on chromosome 17q12, commonly
co-amplified together as the **HER2/ERBB2 amplicon**. All three showed
**negative coefficients** on log(IC50), meaning:

> Higher expression / amplification of these genes predicts a **lower**
> IC50 — i.e., cell lines with more ERBB2 amplicon activity are **more
> sensitive** to Afatinib.

This is consistent with established HER2-targeted therapy biology (Afatinib
targets EGFR/HER2, and ERBB2-amplified tumors/cell lines are known to
respond more strongly to HER2-targeted agents), and serves as a validation
that the pipeline recovers a real, biologically expected signal rather than
spurious features.

## Input Data

This repository does not include raw data files.

Data source: [CCLE (Cancer Cell Line Encyclopedia), Broad 2019 dataset](https://www.cbioportal.org/study/summary?id=ccle_broad_2019),
available via cBioPortal.

Expected files (place under a local `data/` directory):
| File | Description |
|---|---|
| `data_mrna_seq_rpkm_zscores_ref_all_samples.txt` | RNA expression z-scores |
| `data_cna.txt` | Copy number alteration calls |
| `data_drug_treatment_ic50.txt` | Drug treatment IC50 values |

## Output

- Two trained Lasso models, saved via `joblib`:
  - `model_lasso_full_features.pkl` — trained on the full RNA + CNA feature set
  - `model_lasso_variance_filtered_cv.pkl` — trained on the variance-filtered
    feature set, with an additional external cross-validation check
- `selected_features_afatinib.csv` — the non-zero coefficients selected by
  the variance-filtered Lasso model, ranked by absolute magnitude

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
```

## Usage

```bash
python afatinib_biomarker.py
```

## Notes / Limitations

- Train/test R² values are modest (as is typical for pharmacogenomic
  prediction from a single omics-pair on a cell line panel of this size),
  and should be interpreted as evidence of a real but partial signal, not
  a high-accuracy predictive model.
- The three top features (ERBB2, GRB7, MIR4728) are not independent
  biomarkers — they reflect a single underlying event (the HER2 amplicon on
  chr17q12), not three separate biological mechanisms.
- Copy number and expression data are cell-line-derived (in vitro); results
  may not directly generalize to patient tumors without further validation.
