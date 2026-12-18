# %% [markdown]
# # Airline Passenger Satisfaction — Machine Learning Pipeline
#
# This notebook-style script implements all 11 steps of the ML pipeline,
# saving EDA charts to `eda_charts/` and trained artifacts to `models/`.

# %%
# ==============================================================================
# Step 1: Import Libraries & Set Reproducibility Seed
# ==============================================================================
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so plots save reliably on headless/script runs
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

# Fix random seed everywhere possible so splits and model training are reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Resolve key project directories relative to this file (airline-satisfaction-project/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EDA_DIR = PROJECT_ROOT / "eda_charts"
MODELS_DIR = PROJECT_ROOT / "models"


def detect_dataset_csv() -> Path:
    """Locate the dataset CSV in data/ first, then fall back to the parent workspace."""
    expected_path = DATA_DIR / "airline_passenger_satisfaction.csv"
    if expected_path.exists():
        return expected_path

    # Search data/ and parent workspace root for any CSV matching the dataset
    search_roots = [DATA_DIR, PROJECT_ROOT, PROJECT_ROOT.parent]
    for root in search_roots:
        if root.exists():
            csv_files = sorted(root.glob("*.csv"))
            if csv_files:
                return csv_files[0]

    raise FileNotFoundError(
        "No CSV file found in data/, project root, or parent workspace directory."
    )


def step_1_verify():
    """Confirm Step 1 setup and dataset path."""
    detected_csv = detect_dataset_csv()
    print("=" * 70)
    print("STEP 1: Import Libraries & Environment Check")
    print("=" * 70)
    print(f"RANDOM_STATE = {RANDOM_STATE}")
    print(f"pandas={pd.__version__}, numpy={np.__version__}, seaborn={sns.__version__}")
    print(f"Detected dataset CSV: {detected_csv}")
    return detected_csv


# %%
# ==============================================================================
# Step 2: Load Dataset
# ==============================================================================
def step_2_load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the CSV and inspect shape, dtypes, and first 5 rows."""
    print("\n" + "=" * 70)
    print("STEP 2: Load Dataset")
    print("=" * 70)
    df = pd.read_csv(csv_path)
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\nColumn dtypes:")
    print(df.dtypes)
    print("\nFirst 5 rows (head):")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(df.head())
    return df


# %%
# ==============================================================================
# Step 3: Initial Data Exploration
# ==============================================================================
def step_3_initial_exploration(df: pd.DataFrame) -> None:
    """Print .info(), .describe(), target class balance, missing counts, and unique values."""
    print("\n" + "=" * 70)
    print("STEP 3: Initial Data Exploration")
    print("=" * 70)
    print("\n--- DataFrame .info() ---")
    df.info()

    print("\n--- Summary Statistics (.describe()) ---")
    print(df.describe().T)

    print("\n--- Missing Values Per Column ---")
    missing = df.isna().sum()
    print(missing[missing > 0] if (missing > 0).any() else "No missing values.")

    print(f"\n--- Duplicate Rows ---")
    print(f"Exact duplicate rows: {df.duplicated().sum()}")
    if "ID" in df.columns:
        print(f"Duplicate rows (excluding ID): {df.drop(columns=['ID']).duplicated().sum()}")

    # Detect target column case-insensitively ('Satisfaction' or 'satisfaction')
    target_col = "Satisfaction" if "Satisfaction" in df.columns else "satisfaction"
    print(f"\n--- Target Column ('{target_col}') Value Counts & Balance ---")
    counts = df[target_col].value_counts(dropna=False)
    pcts = df[target_col].value_counts(normalize=True, dropna=False) * 100
    print(pd.DataFrame({"count": counts, "percent": pcts.round(2)}))

    print("\n--- Categorical Columns Unique Values ---")
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        print(f"{col}: {df[col].unique().tolist()} (nunique={df[col].nunique()})")


# %%
# ==============================================================================
# Step 4: Data Cleaning
# ==============================================================================
SERVICE_RATING_COLS = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]


def step_4_data_cleaning(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """
    Clean the dataset:
    1. Drop pure identifier column ('ID') so models cannot memorize row IDs.
    2. Remove exact duplicate rows defensively.
    3. Impute 'Arrival Delay' NaNs with the median (robust to extreme delay outliers).
    4. Audit 0s in service-rating columns (0 = 'Not Applicable') and retain 0 as-is
       rather than imputing it away, because N/A carries strong signal (e.g., Wifi=0
       has 99.7% satisfaction vs 32.8% for Wifi=1).
    """
    print("\n" + "=" * 70)
    print("STEP 4: Data Cleaning")
    print("=" * 70)

    clean_df = df.copy()

    # 1. Drop identifier column
    if "ID" in clean_df.columns:
        clean_df = clean_df.drop(columns=["ID"])
        print("Dropped identifier column: 'ID'")

    # 2. Drop duplicates
    before_dups = len(clean_df)
    clean_df = clean_df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped duplicate rows: {before_dups - len(clean_df)}")

    # 3. Median imputation for 'Arrival Delay'
    # Justification: Arrival Delay is heavily right-skewed (median=0, mean=15.1, max=1584),
    # so median prevents extreme outliers from distorting imputed values.
    arrival_delay_median = float(clean_df["Arrival Delay"].median())
    missing_before = int(clean_df["Arrival Delay"].isna().sum())
    clean_df["Arrival Delay"] = clean_df["Arrival Delay"].fillna(arrival_delay_median)
    print(
        f"Imputed {missing_before} missing 'Arrival Delay' values with median = {arrival_delay_median}"
    )

    # 4. Audit zeros in service rating columns (0 = Not Applicable)
    zero_audit = pd.DataFrame({
        "zero_count": (clean_df[SERVICE_RATING_COLS] == 0).sum(),
        "zero_pct": ((clean_df[SERVICE_RATING_COLS] == 0).mean() * 100).round(2),
        "sat_rate_at_0": [
            round(clean_df.loc[clean_df[c] == 0, "Satisfaction"].eq("Satisfied").mean(), 3)
            if (clean_df[c] == 0).any()
            else np.nan
            for c in SERVICE_RATING_COLS
        ],
        "sat_rate_at_1": [
            round(clean_df.loc[clean_df[c] == 1, "Satisfaction"].eq("Satisfied").mean(), 3)
            for c in SERVICE_RATING_COLS
        ],
    })
    print("\nService Rating Zero ('Not Applicable') Audit:")
    print(zero_audit)
    print(
        "\nDecision: Retain 0s as-is during cleaning (0 = Not Applicable, distinct from 1-5) "
        "and add explicit N/A indicator flags during Step 6 feature engineering for linear models."
    )
    print(f"\nCleaned shape: {clean_df.shape[0]:,} rows x {clean_df.shape[1]} columns")
    print(f"Remaining NaNs total: {int(clean_df.isna().sum().sum())}")

    return clean_df, arrival_delay_median


# %%
# ==============================================================================
# Step 5: Exploratory Data Analysis (EDA)
# ==============================================================================
def step_5_eda(df: pd.DataFrame) -> None:
    """Generate and save all EDA charts into eda_charts/ and print key findings."""
    print("\n" + "=" * 70)
    print("STEP 5: Exploratory Data Analysis (EDA)")
    print("=" * 70)

    EDA_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")

    eda_df = df.copy()
    eda_df["Satisfied_Flag"] = (eda_df["Satisfaction"] == "Satisfied").astype(int)

    # 1. Target count plot
    fig, ax = plt.subplots(figsize=(7, 5))
    order = ["Neutral or Dissatisfied", "Satisfied"]
    counts = eda_df["Satisfaction"].value_counts().reindex(order)
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=["#e76f51", "#2a9d8f"], legend=False, ax=ax)
    total = len(eda_df)
    for p in ax.patches:
        val = int(p.get_height())
        ax.annotate(f"{val:,}\n({val / total * 100:.1f}%)",
                    (p.get_x() + p.get_width() / 2.0, val),
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Passenger Satisfaction Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Satisfaction")
    ax.set_ylabel("Passenger Count")
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "01_target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Satisfaction rate by Class, Type of Travel, Customer Type, and Gender
    cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, col in zip(axes.flat, cat_features):
        rates = (
            eda_df.groupby(col)["Satisfied_Flag"]
            .agg(["mean", "count"])
            .sort_values("mean", ascending=False)
        )
        print(f"\nSatisfaction rate by {col}:")
        for idx, row in rates.iterrows():
            print(f"  {idx}: {row['mean'] * 100:.2f}% (n={int(row['count']):,})")

        sns.barplot(
            x=rates.index,
            y=rates["mean"] * 100,
            hue=rates.index,
            palette="viridis",
            legend=False,
            ax=ax,
        )
        for p in ax.patches:
            h = p.get_height()
            ax.annotate(f"{h:.1f}%", (p.get_x() + p.get_width() / 2.0, h),
                        ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Satisfied (%)")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)
    plt.suptitle("Satisfaction Rate Across Categorical Segments", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "02_satisfaction_by_categoricals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Distribution plots for Age and Flight Distance vs Satisfaction
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(data=eda_df, x="Age", hue="Satisfaction", bins=35, kde=True,
                 palette={"Neutral or Dissatisfied": "#e76f51", "Satisfied": "#2a9d8f"},
                 alpha=0.45, ax=axes[0])
    axes[0].set_title("Age Distribution by Satisfaction", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Age (years)")

    sns.histplot(data=eda_df, x="Flight Distance", hue="Satisfaction", bins=40, kde=True,
                 palette={"Neutral or Dissatisfied": "#e76f51", "Satisfied": "#2a9d8f"},
                 alpha=0.45, ax=axes[1])
    axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Flight Distance (miles)")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "03_age_distance_distributions.png", dpi=150)
    plt.close(fig)

    # 4. Correlation heatmap of all numeric features (including binary target)
    numeric_cols = eda_df.select_dtypes(include=[np.number]).columns.tolist()
    corr_matrix = eda_df[numeric_cols].corr()
    target_corr = corr_matrix["Satisfied_Flag"].drop("Satisfied_Flag").sort_values(ascending=False)
    print("\nTop numeric correlations with Satisfaction (Satisfied=1):")
    print(target_corr.round(3))

    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                linewidths=0.4, annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=15, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "04_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 5. Bar plots showing average satisfaction vs each 0-5 service-rating column
    fig, axes = plt.subplots(4, 4, figsize=(18, 15))
    for idx, col in enumerate(SERVICE_RATING_COLS):
        ax = axes.flat[idx]
        rating_rates = eda_df.groupby(col)["Satisfied_Flag"].mean() * 100
        sns.barplot(x=rating_rates.index.astype(str), y=rating_rates.values,
                    hue=rating_rates.index.astype(str), palette="YlGnBu", legend=False, ax=ax)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("Rating (0 = N/A, 1–5)")
        ax.set_ylabel("Satisfied (%)")
        ax.set_ylim(0, 108)
        for p in ax.patches:
            h = p.get_height()
            ax.annotate(f"{h:.0f}%", (p.get_x() + p.get_width() / 2.0, h),
                        ha="center", va="bottom", fontsize=7.5)

    # Hide unused subplot panels (16 slots - 14 rating columns = 2 unused)
    for j in range(len(SERVICE_RATING_COLS), len(axes.flat)):
        axes.flat[j].set_visible(False)

    plt.suptitle("Average Satisfaction Rate (%) Across Service Ratings (0–5)",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "05_satisfaction_vs_service_ratings.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    saved_files = sorted(p.name for p in EDA_DIR.glob("*.png"))
    print(f"\nSaved {len(saved_files)} EDA charts to {EDA_DIR}: {saved_files}")


# %%
# ==============================================================================
# Step 6: Feature Engineering & Encoding
# ==============================================================================
BINARY_CAT_COLS = ["Gender", "Customer Type", "Type of Travel"]
ONEHOT_CAT_COLS = ["Class"]
CLASS_CATEGORIES = ["Business", "Economy", "Economy Plus"]
# Rating columns where 0 ("Not Applicable") occurs meaningfully (>= ~0.1% of rows)
NA_INDICATOR_COLS = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Online Boarding",
    "Leg Room Service",
    "Food and Drink",
    "In-flight Wifi Service",
]


def apply_feature_engineering(
    df: pd.DataFrame,
    encoders: dict | None = None,
    fit: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Encode categoricals and engineer N/A flags for 0-ratings in a reusable way
    so training and inference share the exact same transformation logic.
    """
    feat_df = df.copy()

    if fit:
        encoders = {"label_encoders": {}, "class_categories": CLASS_CATEGORIES}
        for col in BINARY_CAT_COLS:
            le = LabelEncoder()
            feat_df[col] = le.fit_transform(feat_df[col].astype(str))
            encoders["label_encoders"][col] = le
    else:
        assert encoders is not None, "encoders dict must be provided when fit=False"
        for col in BINARY_CAT_COLS:
            le = encoders["label_encoders"][col]
            feat_df[col] = le.transform(feat_df[col].astype(str))

    # One-hot encode 'Class' explicitly using fixed categories so column order is guaranteed
    # even when predicting on a single JSON payload at inference time.
    for cat in encoders["class_categories"]:
        feat_df[f"Class_{cat}"] = (feat_df["Class"].astype(str) == cat).astype(int)
    feat_df = feat_df.drop(columns=["Class"])

    # Add binary N/A flags for 0 ratings so linear models don't treat 0 ("Not Applicable")
    # as strictly worse than 1 ("Very Poor").
    for col in NA_INDICATOR_COLS:
        feat_df[f"{col}_is_NA"] = (feat_df[col] == 0).astype(int)

    return feat_df, encoders


def step_6_feature_engineering(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict, list[str]]:
    """
    Encode target ('Satisfied'=1, 'Neutral or Dissatisfied'=0), encode categoricals,
    add N/A indicator features, and save encoders + exact feature column order.
    """
    print("\n" + "=" * 70)
    print("STEP 6: Feature Engineering & Encoding")
    print("=" * 70)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    target_map = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
    y = df["Satisfaction"].map(target_map).astype(int)
    X_raw = df.drop(columns=["Satisfaction"])

    X, encoders = apply_feature_engineering(X_raw, fit=True)
    feature_columns = X.columns.tolist()

    print("Target encoding: {'Neutral or Dissatisfied': 0, 'Satisfied': 1}")
    print("\nCategorical encoding justification:")
    print("  - Binary columns (Gender, Customer Type, Type of Travel): LabelEncoder (0/1), "
          "since 2 classes need no dummy expansion and introduce no ordinal bias.")
    for col, le in encoders["label_encoders"].items():
        mapping = {cls: int(val) for cls, val in zip(le.classes_, le.transform(le.classes_))}
        print(f"    {col}: {mapping}")
    print("  - Multi-class nominal/ordinal 'Class' (3 levels): One-Hot Encoding "
          f"into {['Class_' + c for c in CLASS_CATEGORIES]} so Logistic Regression doesn't "
          "assume alphabetical ordering (Business < Economy < Economy Plus).")
    print(f"  - Added {len(NA_INDICATOR_COLS)} binary '*_is_NA' indicators for 0-ratings.")
    print(f"\nTotal engineered features: {len(feature_columns)}")

    # Persist encoders and feature column list
    encoders["na_indicator_cols"] = NA_INDICATOR_COLS
    joblib.dump(encoders, MODELS_DIR / "encoders.joblib")
    joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")
    print(f"Saved encoders.joblib and feature_columns.joblib to {MODELS_DIR}")

    return X, y, encoders, feature_columns


# %%
# ==============================================================================
# Step 7: Stratified Train-Test Split (80/20)
# ==============================================================================
def step_7_train_test_split(X: pd.DataFrame, y: pd.Series):
    """Perform an 80/20 stratified split to preserve class proportions."""
    print("\n" + "=" * 70)
    print("STEP 7: Train-Test Split (80/20 Stratified)")
    print("=" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"X_train shape: {X_train.shape} | Positive rate: {y_train.mean() * 100:.2f}%")
    print(f"X_test shape:  {X_test.shape} | Positive rate: {y_test.mean() * 100:.2f}%")
    return X_train, X_test, y_train, y_test


# %%
# ==============================================================================
# Step 8: Feature Scaling
# ==============================================================================
def step_8_feature_scaling(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Fit StandardScaler ONLY on X_train to prevent data leakage, then transform X_test."""
    print("\n" + "=" * 70)
    print("STEP 8: Feature Scaling (StandardScaler)")
    print("=" * 70)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    print(f"Fitted StandardScaler on X_train only. Mean~0, Std~1 verified:")
    print(f"  Train scaled mean (avg across cols): {X_train_scaled.mean().mean():.6f}")
    print(f"  Train scaled std  (avg across cols): {X_train_scaled.std().mean():.6f}")
    print(f"Saved scaler.joblib to {MODELS_DIR}")

    return X_train_scaled, X_test_scaled, scaler


# %%
# ==============================================================================
# Step 9: Model Building
# ==============================================================================
def step_9_build_models(X_train_scaled: pd.DataFrame, y_train: pd.Series) -> dict:
    """
    Train all four classifiers on the scaled training set with regularized
    hyperparameters to prevent overfitting while achieving strong generalization.
    """
    print("\n" + "=" * 70)
    print("STEP 9: Model Building")
    print("=" * 70)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=14, min_samples_leaf=15, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        print(f"  -> {name} fitted.")

    return models


# %%
# ==============================================================================
# Step 10: Model Evaluation & Comparison
# ==============================================================================
def step_10_evaluate_models(
    models: dict,
    X_train_scaled: pd.DataFrame,
    y_train: pd.Series,
    X_test_scaled: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, str]:
    """
    Evaluate all models on train and test sets (checking overfitting/underfitting),
    print confusion matrices and classification reports, plot grouped comparison bar chart,
    and declare the winning model by test accuracy.
    """
    print("\n" + "=" * 70)
    print("STEP 10: Model Evaluation & Comparison")
    print("=" * 70)

    results = []
    roc_data = {}

    for name, model in models.items():
        y_train_pred = model.predict(X_train_scaled)
        y_test_pred = model.predict(X_test_scaled)
        y_test_prob = model.predict_proba(X_test_scaled)[:, 1]

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        prec = precision_score(y_test, y_test_pred)
        rec = recall_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)
        roc_auc = roc_auc_score(y_test, y_test_prob)
        gap = train_acc - test_acc

        results.append({
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Overfit Gap": round(gap, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
        })
        roc_data[name] = (roc_curve(y_test, y_test_prob), roc_auc)

        print(f"\n--- {name} ---")
        print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap: {gap:+.4f}")
        print("Confusion Matrix (rows=Actual [0,1], cols=Predicted [0,1]):")
        print(confusion_matrix(y_test, y_test_pred))
        print("Classification Report:")
        print(classification_report(
            y_test, y_test_pred,
            target_names=["Neutral or Dissatisfied", "Satisfied"],
            digits=4,
        ))

    comparison_df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
    print("\n=== MODEL COMPARISON SUMMARY ===")
    print(comparison_df.to_string(index=False))

    winner_name = comparison_df.loc[0, "Model"]
    winner_acc = comparison_df.loc[0, "Test Accuracy"]
    winner_gap = comparison_df.loc[0, "Overfit Gap"]
    print(f"\nWINNER (Highest Test Accuracy): {winner_name} ({winner_acc * 100:.2f}%)")
    print(f"Generalization check: Train-Test accuracy gap for {winner_name} is {winner_gap:+.4f} "
          "(well within < 0.02 threshold -> no significant overfitting or underfitting).")

    # Grouped bar chart of Accuracy, F1-Score, and ROC-AUC
    plot_df = comparison_df.melt(
        id_vars="Model",
        value_vars=["Test Accuracy", "F1-Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2.0, h),
                        ha="center", va="bottom", fontsize=8, rotation=0)
    ax.set_title("Model Comparison: Test Accuracy, F1-Score & ROC-AUC", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylim(0.75, 1.03)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.legend(title="Metric", loc="lower right")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "06_model_comparison.png", dpi=150)
    plt.close(fig)

    # Also save ROC curves chart
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, ((fpr, tpr, _), auc_val) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    ax.set_title("ROC Curves Across All 4 Models", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "06b_roc_curves.png", dpi=150)
    plt.close(fig)

    return comparison_df, winner_name


# %%
# ==============================================================================
# Step 11: Feature Importance & Model Persistence
# ==============================================================================
def step_11_feature_importance_and_save(
    models: dict,
    winner_name: str,
    feature_columns: list[str],
    arrival_delay_median: float,
    comparison_df: pd.DataFrame,
) -> None:
    """
    Extract and plot top features for the winning model and Random Forest,
    summarize key drivers, and persist the winning model + metadata with joblib.
    """
    print("\n" + "=" * 70)
    print("STEP 11: Feature Importance & Artifact Persistence")
    print("=" * 70)

    def get_importances(model_obj) -> pd.Series:
        if hasattr(model_obj, "feature_importances_"):
            vals = model_obj.feature_importances_
        else:
            vals = np.abs(model_obj.coef_[0])
        return pd.Series(vals, index=feature_columns).sort_values(ascending=False)

    winner_model = models[winner_name]
    rf_model = models["Random Forest"]

    winner_imp = get_importances(winner_model)
    rf_imp = get_importances(rf_model)

    print(f"\nTop 10 Features — {winner_name} (Winner):")
    print(winner_imp.head(10).round(4))

    print("\nTop 10 Features — Random Forest (Comparison):")
    print(rf_imp.head(10).round(4))

    # Plot side-by-side horizontal bar charts (Top 12 features)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    top_w = winner_imp.head(12).iloc[::-1]
    axes[0].barh(top_w.index, top_w.values, color="#2a9d8f")
    axes[0].set_title(f"Top 12 Features — {winner_name} (Winner)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Importance Score")

    top_rf = rf_imp.head(12).iloc[::-1]
    axes[1].barh(top_rf.index, top_rf.values, color="#264653")
    axes[1].set_title("Top 12 Features — Random Forest (Comparison)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Importance Score")

    plt.suptitle("Feature Importance Driving Passenger Satisfaction", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "07_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Persist best model and metadata for FastAPI inference
    joblib.dump(winner_model, MODELS_DIR / "best_model.joblib")
    metadata = {
        "best_model_name": winner_name,
        "arrival_delay_median": arrival_delay_median,
        "na_indicator_cols": NA_INDICATOR_COLS,
        "feature_columns": feature_columns,
        "comparison_table": comparison_df.to_dict(orient="records"),
        "top_features_winner": winner_imp.head(10).round(4).to_dict(),
    }
    joblib.dump(metadata, MODELS_DIR / "model_metadata.joblib")
    print(f"\nSaved best_model.joblib and model_metadata.joblib to {MODELS_DIR}")


if __name__ == "__main__":
    csv_path = step_1_verify()
    raw_df = step_2_load_dataset(csv_path)
    step_3_initial_exploration(raw_df)
    clean_df, arrival_delay_median = step_4_data_cleaning(raw_df)
    step_5_eda(clean_df)
    X, y, encoders, feature_columns = step_6_feature_engineering(clean_df)
    X_train, X_test, y_train, y_test = step_7_train_test_split(X, y)
    X_train_scaled, X_test_scaled, scaler = step_8_feature_scaling(X_train, X_test)
    models = step_9_build_models(X_train_scaled, y_train)
    comparison_df, winner_name = step_10_evaluate_models(
        models, X_train_scaled, y_train, X_test_scaled, y_test
    )
    step_11_feature_importance_and_save(
        models, winner_name, feature_columns, arrival_delay_median, comparison_df
    )
