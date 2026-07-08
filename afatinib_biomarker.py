"""
Afatinib IC50 Biomarker Discovery
-----------------------------------
Identifies gene expression (RNA) and copy number (CNA) features that predict
Afatinib sensitivity across a panel of cancer cell lines, using Lasso
regression for feature selection.

Data source: CCLE (Cancer Cell Line Encyclopedia), Broad 2019 dataset,
distributed via cBioPortal (ccle_broad_2019 study).

Expected input files (place under a local `data/` directory):
- data_mrna_seq_rpkm_zscores_ref_all_samples.txt : RNA expression z-scores
- data_cna.txt                                    : copy number alteration calls
- data_drug_treatment_ic50.txt                    : drug treatment IC50 values

Two Lasso models are trained and compared:
1. A model using ALL RNA + CNA features (~10,000+ features).
2. A model using only the top 5,000 most-variable RNA genes + all CNA
   features, additionally evaluated with an external 5-fold cross-validation
   to check generalization.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer
import joblib


# ---------------------------------------------------------------------------
# Config -- update these paths to point at your local data files
# ---------------------------------------------------------------------------
RNA_FILE = "data/data_mrna_seq_rpkm_zscores_ref_all_samples.txt"
CNA_FILE = "data/data_cna.txt"
DRUG_FILE = "data/data_drug_treatment_ic50.txt"
DRUG_OF_INTEREST = "Afatinib-1"
TOP_N_VARIANT_GENES = 5000

MODEL_FULL_FEATURES_OUT = "model_lasso_full_features.pkl"
MODEL_VARIANCE_FILTERED_CV_OUT = "model_lasso_variance_filtered_cv.pkl"
SELECTED_FEATURES_OUT = "selected_features_afatinib.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def impute_missing(df):
    """
    Drop features with >20% missingness. For remaining missingness:
    - if negligible (<1%), impute with the per-feature median
    - otherwise, use KNN imputation (k=5) to better preserve structure
    """
    feature_nan_rate = df.isna().mean(axis=0)
    high_missing = feature_nan_rate[feature_nan_rate > 0.20]
    if len(high_missing) > 0:
        df = df.drop(columns=high_missing.index)

    remaining_nan_rate = (df.isna().sum().sum() / df.size) * 100

    if remaining_nan_rate == 0:
        print("No NaN to impute")
        return df
    if remaining_nan_rate < 1.0:
        print("Median imputation")
        return df.fillna(df.median(axis=0))

    print("KNN imputation")
    imputer = KNNImputer(n_neighbors=5)
    return pd.DataFrame(imputer.fit_transform(df), index=df.index, columns=df.columns)


# ---------------------------------------------------------------------------
# 1. Load RNA expression data
# ---------------------------------------------------------------------------
RNA_raw = pd.read_csv(RNA_FILE, sep="\t", comment="#")
RNA_raw = RNA_raw.set_index("Hugo_Symbol").T
RNA_raw.index = RNA_raw.index.str.split("_").str[0]

RNA_imputed = impute_missing(RNA_raw)

# ---------------------------------------------------------------------------
# 2. Load copy number alteration (CNA) data
# ---------------------------------------------------------------------------
CNA_raw = pd.read_csv(CNA_FILE, sep="\t", comment="#")
CNA_raw = CNA_raw.set_index("Hugo_Symbol").T
CNA_raw.index = CNA_raw.index.str.split("_").str[0]

# ---------------------------------------------------------------------------
# 3. Load drug response (IC50) data for the drug of interest
# ---------------------------------------------------------------------------
drug_data = pd.read_csv(DRUG_FILE, sep="\t")
drug_data = drug_data.drop(columns=["NAME", "URL", "DESCRIPTION"])
drug_data = drug_data.set_index("ENTITY_STABLE_ID").T
drug_data.index = drug_data.index.str.split("_").str[0]

drug_response = drug_data[DRUG_OF_INTEREST].dropna()

# Log-transform IC50 (log1p handles any zero values safely)
drug_response_log = np.log1p(drug_response.astype(float))

sns.boxplot(x=drug_response_log)
plt.title(f"{DRUG_OF_INTEREST} log(IC50) distribution")
plt.show()

# ---------------------------------------------------------------------------
# 4. Align cell lines across RNA, CNA, and drug response data
# ---------------------------------------------------------------------------
common_cell_lines = RNA_imputed.index.intersection(CNA_raw.index).intersection(drug_response_log.index)
print(f"Cell lines common to all three data sources: {len(common_cell_lines)}")

RNA_filtered = RNA_imputed.loc[common_cell_lines]
CNA_filtered = CNA_raw.loc[common_cell_lines]
drug_response_filtered = drug_response_log.loc[common_cell_lines]

# Drop any duplicate cell line entries (keep first occurrence)
RNA_filtered = RNA_filtered[~RNA_filtered.index.duplicated(keep="first")]
CNA_filtered = CNA_filtered[~CNA_filtered.index.duplicated(keep="first")]
drug_response_filtered = drug_response_filtered[~drug_response_filtered.index.duplicated(keep="first")]

# ---------------------------------------------------------------------------
# 5. Build a variance-filtered RNA feature set (top N most variable genes)
# ---------------------------------------------------------------------------
gene_variance = RNA_filtered.var()
top_genes = gene_variance.nlargest(TOP_N_VARIANT_GENES).index
RNA_variance_filtered = RNA_filtered[top_genes].copy()
RNA_variance_filtered.columns = ["RNA_" + col for col in RNA_variance_filtered.columns]

# Prefix full RNA/CNA columns so feature origin is identifiable after merging
RNA_filtered.columns = ["RNA_" + col for col in RNA_filtered.columns]
CNA_filtered.columns = ["CNA_" + col for col in CNA_filtered.columns]

# ---------------------------------------------------------------------------
# 6. Model 1: Lasso on the FULL feature set (all RNA genes + all CNA)
# ---------------------------------------------------------------------------
merged_data_full = pd.concat([RNA_filtered, CNA_filtered], axis=1)

X = merged_data_full
Y = drug_response_filtered

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)

# Baseline (unregularized) linear regression for reference
baseline_model = LinearRegression()
baseline_model.fit(X_train, Y_train)
print(f"Baseline Linear Regression R-squared (train): {baseline_model.score(X_train, Y_train)}")

alphas = np.logspace(-4, 1, 100)
model_lasso_full = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso", LassoCV(cv=5, alphas=alphas, random_state=42, max_iter=10000)),
])
model_lasso_full.fit(X_train, Y_train)

lasso_coef_full = model_lasso_full.named_steps["lasso"].coef_
print(f"[Full feature model] Genes/features selected: {(lasso_coef_full != 0).sum()}")
print(f"[Full feature model] Best alpha: {model_lasso_full.named_steps['lasso'].alpha_:.4f}")
print(f"[Full feature model] Train R2: {r2_score(Y_train, model_lasso_full.predict(X_train)):.3f}")
print(f"[Full feature model] Test R2: {r2_score(Y_test, model_lasso_full.predict(X_test)):.3f}")

coefficients_full = pd.Series(lasso_coef_full, index=X_train.columns)
selected_full = coefficients_full[coefficients_full != 0]
print(selected_full.abs().sort_values(ascending=False).head(20))

if "CNA_ERBB2" in selected_full.index:
    print(f"CNA_ERBB2 coefficient: {selected_full['CNA_ERBB2']:.4f}")

# ---------------------------------------------------------------------------
# 7. Model 2: Lasso on the VARIANCE-FILTERED feature set, plus external CV
# ---------------------------------------------------------------------------
merged_data_variance_filtered = pd.concat([RNA_variance_filtered, CNA_filtered], axis=1)

X_vf = merged_data_variance_filtered
Y_vf = drug_response_filtered
X_train_vf, X_test_vf, Y_train_vf, Y_test_vf = train_test_split(X_vf, Y_vf, test_size=0.2)

model_lasso_variance_filtered = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso", LassoCV(cv=5, alphas=alphas, random_state=42, max_iter=10000)),
])
model_lasso_variance_filtered.fit(X_train_vf, Y_train_vf)

lasso_coef_vf = model_lasso_variance_filtered.named_steps["lasso"].coef_
print(f"[Variance-filtered model] Genes/features selected: {(lasso_coef_vf != 0).sum()}")
print(f"[Variance-filtered model] Best alpha: {model_lasso_variance_filtered.named_steps['lasso'].alpha_:.4f}")
print(f"[Variance-filtered model] Train R2: {r2_score(Y_train_vf, model_lasso_variance_filtered.predict(X_train_vf)):.3f}")
print(f"[Variance-filtered model] Test R2: {r2_score(Y_test_vf, model_lasso_variance_filtered.predict(X_test_vf)):.3f}")

coefficients_vf = pd.Series(lasso_coef_vf, index=X_train_vf.columns)
selected_vf = coefficients_vf[coefficients_vf != 0]
print(selected_vf.abs().sort_values(ascending=False).head(20))

# Key HER2/ERBB2-amplicon features (ERBB2, GRB7, MIR4728 sit together on
# chromosome 17q12 and are commonly co-amplified)
for feature in ["RNA_ERBB2", "RNA_GRB7", "CNA_MIR4728"]:
    if feature in selected_vf.index:
        print(f"{feature} coefficient: {selected_vf[feature]:.4f}")

# Negative coefficients here mean: higher expression/amplification of that
# feature is associated with LOWER predicted log(IC50) -- i.e. the cell line
# is MORE sensitive to Afatinib at higher expression of that gene. This is
# consistent with known HER2-targeted therapy biology (Afatinib targets
# EGFR/HER2; ERBB2-amplified lines are expected to be more drug-sensitive).

# External 5-fold cross-validation to check generalization of this model
cv_scores = cross_val_score(model_lasso_variance_filtered, X_vf, Y_vf, cv=5, scoring="r2")
print(f"CV R2 scores: {cv_scores}")
print(f"Mean CV R2: {cv_scores.mean():.3f}")
print(f"Std: {cv_scores.std():.3f}")

# ---------------------------------------------------------------------------
# 8. Save models and selected features
# ---------------------------------------------------------------------------
joblib.dump(model_lasso_full, MODEL_FULL_FEATURES_OUT)
print(f"Saved full-feature model to {MODEL_FULL_FEATURES_OUT}")

joblib.dump(model_lasso_variance_filtered, MODEL_VARIANCE_FILTERED_CV_OUT)
print(f"Saved variance-filtered (cross-validated) model to {MODEL_VARIANCE_FILTERED_CV_OUT}")

selected_vf.to_csv(SELECTED_FEATURES_OUT)
print(f"Saved selected features to {SELECTED_FEATURES_OUT}")
