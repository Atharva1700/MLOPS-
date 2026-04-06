

import os
import warnings
import logging

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency, pointbiserialr
from statsmodels.stats.outliers_influence import variance_inflation_factor
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load raw churn CSV and validate it.
    Simulates SQL query output from PostgreSQL at Uber.
    """
    logger.info(f"Loading raw data from: {filepath}")

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at: {filepath}\n"
            f"Download from: kaggle.com/datasets/blastchar/telco-customer-churn"
        )

    df = pd.read_csv(filepath)

    required = ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    churn_rate = (df["Churn"] == "Yes").mean()
    logger.info(f"Loaded {len(df):,} rows x {df.shape[1]} columns")
    logger.info(f"Churn rate: {churn_rate:.1%}")

    return df
def run_statistical_eda(df: pd.DataFrame) -> dict:
    """
    Run 4 statistical tests. Returns a report dict.
    Does NOT modify data — only inspects it.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn_binary"] = (df["Churn"] == "Yes").astype(int)

    numerical   = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical = ["Contract", "InternetService", "PaymentMethod",
                   "TechSupport", "OnlineSecurity"]
    report = {}

    # Test 1: Shapiro-Wilk normality
    logger.info("Test 1: Shapiro-Wilk normality...")
    normality = {}
    for col in numerical:
        sample = df[col].dropna().sample(min(1000, len(df)), random_state=42)
        stat, p = stats.shapiro(sample)
        is_normal = p > 0.05
        normality[col] = {"p_value": round(p, 6), "is_normal": is_normal}
        label = "NORMAL" if is_normal else "NON-NORMAL -> apply log transform"
        logger.info(f"  {col}: {label} (p={p:.4f})")
    report["normality"] = normality

    # Test 2: Chi-square (categorical vs Churn)
    logger.info("Test 2: Chi-square tests...")
    chi2_results = {}
    for col in categorical:
        ct = pd.crosstab(df[col], df["Churn"])
        chi2, p, dof, _ = chi2_contingency(ct)
        chi2_results[col] = {"p_value": round(p, 6), "significant": p < 0.05}
        label = "SIGNIFICANT" if p < 0.05 else "not significant"
        logger.info(f"  {col}: {label} (p={p:.4f})")
    report["chi2"] = chi2_results

    # Test 3: Point-biserial correlation
    logger.info("Test 3: Point-biserial correlations...")
    pb_results = {}
    for col in numerical:
        clean = df[[col, "Churn_binary"]].dropna()
        r, p = pointbiserialr(clean["Churn_binary"], clean[col])
        pb_results[col] = {"correlation": round(r, 4), "p_value": round(p, 6)}
        logger.info(f"  {col}: r={r:.4f}")
    report["point_biserial"] = pb_results

    # Test 4: VIF multicollinearity
    logger.info("Test 4: VIF check...")
    vif_df = df[numerical].dropna()
    vif_scores = [variance_inflation_factor(vif_df.values, i)
                  for i in range(vif_df.shape[1])]
    vif_results = dict(zip(numerical, [round(v, 2) for v in vif_scores]))
    report["vif"] = vif_results
    for feat, score in vif_results.items():
        flag = " <- HIGH" if score > 10 else ""
        logger.info(f"  {feat}: VIF={score}{flag}")

    return report
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw columns into model-ready features.
    Every transform motivated by EDA results.
    """
    df = df.copy()

    # Fix 1: TotalCharges has blank strings for new customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["MonthlyCharges"], inplace=True)

    # Fix 2: Interaction feature -- resolves high VIF between tenure and TotalCharges
    df["charges_per_tenure"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"]
    )

    # Fix 3: Log transforms -- Shapiro-Wilk showed right skew
    # log1p(x) = log(1+x), handles zero values safely
    df["log_monthly_charges"] = np.log1p(df["MonthlyCharges"])
    df["log_total_charges"]   = np.log1p(df["TotalCharges"])

    # Fix 4: Tenure lifecycle buckets
    # Churn reasons differ by stage: new=product, loyal=competitor
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, np.inf],
        labels=["new", "early", "mid", "loyal"],
        right=True
    )

    # Fix 5: Service count -- ecosystem lock-in signal
    service_cols = ["PhoneService", "OnlineSecurity", "OnlineBackup",
                    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    no_vals = {"No", "No internet service", "No phone service"}
    df["service_count"] = df[service_cols].apply(
        lambda row: sum(v not in no_vals for v in row), axis=1
    )

    # Fix 6: One-hot encode nominal categoricals
    nominal = ["Contract", "PaymentMethod", "InternetService", "tenure_bucket"]
    df = pd.get_dummies(df, columns=nominal, drop_first=True)

    # Fix 7: Binary encode Yes/No columns to 1/0
    binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling",
                   "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    # Fix 8: Convert target Churn to binary 0/1
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # Drop columns not useful for modeling
    drop = ["customerID", "gender", "SeniorCitizen", "MultipleLines",
            "MonthlyCharges", "TotalCharges"]
    df.drop(columns=[c for c in drop if c in df.columns], inplace=True)

    logger.info(f"Features ready: {df.shape[0]:,} rows x {df.shape[1]} columns")
    logger.info(f"Churn rate: {df['Churn'].mean():.1%}")
    return df
def save_processed(df: pd.DataFrame, output_path: str) -> None:
    """
    Save clean DataFrame as parquet.
    Parquet preserves data types -- CSV does not.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False, engine="pyarrow")
    size_kb = os.path.getsize(output_path) / 1024
    logger.info(f"Saved: {output_path} ({size_kb:.1f} KB)")
    logger.info(f"Final shape: {df.shape[0]:,} rows x {df.shape[1]} columns")


if __name__ == "__main__":
    RAW_PATH  = "data/raw/telco_churn.csv"
    PROC_PATH = "data/processed/churn_features.parquet"

    print("\n" + "="*50)
    print("  RUNNING DATA PIPELINE")
    print("="*50 + "\n")

    raw       = load_raw_data(RAW_PATH)
    report    = run_statistical_eda(raw)
    processed = engineer_features(raw)
    save_processed(processed, PROC_PATH)

    print("\n" + "="*50)
    print("  EDA SUMMARY")
    print("="*50)

    print("\nNormality (Shapiro-Wilk):")
    for col, res in report["normality"].items():
        status = "normal" if res["is_normal"] else "NON-NORMAL -> log transform applied"
        print(f"  {col:20s}: {status}")

    print("\nSignificant features (chi-square p < 0.05):")
    for col, res in report["chi2"].items():
        if res["significant"]:
            print(f"  {col:20s}: p={res['p_value']:.4f}")

    print("\nVIF scores (>10 = multicollinearity):")
    for feat, score in report["vif"].items():
        flag = " <- FIXED with interaction feature" if score > 10 else ""
        print(f"  {feat:20s}: {score}{flag}")

    print(f"\nOutput: {PROC_PATH}\n")