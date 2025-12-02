import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import joblib
import warnings
warnings.filterwarnings("ignore")

DATA_PATH = Path("mental_health_social_media_dataset.csv")

# -------------------------------------------------
# Helpers: Data loading and feature engineering
# -------------------------------------------------
@st.cache_data
def load_raw_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for col in ["gender", "platform"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.title().str.strip()

    # numeric fill
    for col in df.select_dtypes("number").columns:
        df[col].fillna(df[col].median(), inplace=True)

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Screen time
    df["total_screen_hours"] = df["daily_screen_time_min"] / 60
    df["social_media_hours"] = df["social_media_time_min"] / 60

    # Interactions
    df["interaction_balance"] = (
        df["positive_interactions_count"] - df["negative_interactions_count"]
    )
    df["total_interactions"] = (
        df["positive_interactions_count"] + df["negative_interactions_count"]
    )
    df["neg_ratio"] = df["negative_interactions_count"] / (df["total_interactions"] + 1e-6)

    # Date features
    if "date" in df.columns:
        df["month"] = df["date"].dt.month
    else:
        df["month"] = 0

    return df


def add_stress_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def z(col):
        return (df[col] - df[col].mean()) / (df[col].std() + 1e-9)

    # Realistic noisy stress score
    df["stress_score"] = (
        0.32 * z("neg_ratio") +
        0.25 * z("total_screen_hours") +
        0.18 * z("social_media_hours") +
        0.15 * z("interaction_balance") +
        0.10 * np.random.normal(0, 1, len(df))  # noise
    )

    df["stress_class"] = pd.qcut(
        df["stress_score"], 3, labels=["low", "medium", "high"]
    )

    return df


@st.cache_data
def load_prepared_data(path: Path):
    df = load_raw_data(path)
    df = add_features(df)
    df = add_stress_label(df)
    return df


# -------------------------------------------------
# Model training utilities
# -------------------------------------------------
def get_feature_matrix(df: pd.DataFrame):
    feature_cols = [
        "age",
        "total_screen_hours",
        "social_media_hours",
        "neg_ratio",
        "interaction_balance",
        "positive_interactions_count",
        "negative_interactions_count",
        "month",
    ]
    X = df[feature_cols].copy()
    y = df["stress_class"].copy()
    return X, y, feature_cols


def get_models():
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=400, multi_class="multinomial"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=8, random_state=42
        ),
        "SVM (RBF)": SVC(kernel="rbf", C=2, gamma="scale")
    }
    return models


def train_and_select_model(X_train, y_train, cv_splits=5):
    models = get_models()
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    results = {}

    best_name = None
    best_score = -1.0
    best_pipe = None

    for name, model in models.items():
        pipe = Pipeline(
            [("scaler", StandardScaler()), ("model", model)]
        )
        scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="accuracy"
        )
        results[name] = (scores.mean(), scores.std())

        if scores.mean() > best_score:
            best_score = scores.mean()
            best_name = name
            best_pipe = pipe

    best_pipe.fit(X_train, y_train)
    return best_name, best_pipe, results


# -------------------------------------------------
# Streamlit UI
# -------------------------------------------------
st.set_page_config(
    page_title="Stress Prediction from Social Media Behaviour",
    layout="wide"
)

st.title("🧠 Stress Prediction from Social Media Behaviour")
st.write(
    """
This dashboard builds a **generalized stress classifier** from social-media usage, 
screen time and interaction patterns. It uses a *noisy, multi-factor stress score* 
so the model does not overfit and reflects realistic behaviour instead of a 
perfect mathematical rule.
"""
)

if not DATA_PATH.exists():
    st.error(f"CSV not found at: {DATA_PATH.resolve()}")
    st.stop()

df = load_prepared_data(DATA_PATH)
X, y, feature_cols = get_feature_matrix(df)

st.subheader("📂 Dataset Snapshot")
st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
st.dataframe(df.head())

# EDA
st.markdown("---")
st.subheader("📊 Quick Exploratory Analysis")

col1, col2 = st.columns(2)

with col1:
    st.write("Stress Class Distribution")
    fig1, ax1 = plt.subplots(figsize=(4, 3))
    sns.countplot(x=df["stress_class"], ax=ax1)
    ax1.set_xlabel("Stress Class")
    st.pyplot(fig1)

with col2:
    st.write("Screen Hours vs Stress")
    fig2 = sns.scatterplot(
        data=df,
        x="total_screen_hours",
        y="social_media_hours",
        hue="stress_class"
    )
    plt.title("Screen Time vs Social Media Time")
    st.pyplot(fig2.get_figure())
    plt.close(fig2.get_figure())

st.markdown("---")

# Sidebar settings
st.sidebar.header("Training Controls")
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
cv_splits = st.sidebar.slider("CV folds", 3, 10, 5, 1)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, stratify=y, random_state=42
)

st.subheader("🤖 Training & Evaluation")

if st.button("Run Training Pipeline"):
    best_name, best_pipe, cv_results = train_and_select_model(
        X_train, y_train, cv_splits
    )

    st.session_state["best_name"] = best_name
    st.session_state["best_pipe"] = best_pipe
    st.session_state["feature_cols"] = feature_cols
    st.session_state["X_test"] = X_test
    st.session_state["y_test"] = y_test

    # CV results
    st.write("Cross-validation accuracy (train set):")
    res_df = pd.DataFrame(
        [
            {"Model": name, "Mean Accuracy": m, "Std": s}
            for name, (m, s) in cv_results.items()
        ]
    ).sort_values("Mean Accuracy", ascending=False)
    st.dataframe(res_df, use_container_width=True)

    # Test performance
    y_pred = best_pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.write(f"📌 Test Accuracy: **{acc:.3f}**")

    st.text("Classification report:")
    st.text(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred, labels=["low", "medium", "high"])
    fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["low", "medium", "high"],
        yticklabels=["low", "medium", "high"],
        ax=ax_cm
    )
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    st.pyplot(fig_cm)

st.markdown("---")

# Prediction section
st.subheader("🔮 Predict Stress Level for a New User")

if "best_pipe" not in st.session_state:
    st.info("Train the model first using the **Run Training Pipeline** button above.")
else:
    best_pipe = st.session_state["best_pipe"]
    feature_cols = st.session_state["feature_cols"]

    with st.form("predict_form"):
        age = st.number_input("Age", min_value=10, max_value=80, value=20)
        total_screen_hours = st.slider("Total Screen Hours/day", 0.0, 18.0, 5.0, 0.5)
        social_media_hours = st.slider("Social Media Hours/day", 0.0, 18.0, 3.0, 0.5)
        negative_interactions = st.number_input("Negative Interactions/day", 0, 200, 5)
        positive_interactions = st.number_input("Positive Interactions/day", 0, 200, 10)
        month = st.slider("Month", 1, 12, 6)

        submitted = st.form_submit_button("Predict")

    if submitted:
        total_interactions = positive_interactions + negative_interactions
        neg_ratio = negative_interactions / (total_interactions + 1e-6)
        interaction_balance = positive_interactions - negative_interactions

        row = {
            "age": age,
            "total_screen_hours": total_screen_hours,
            "social_media_hours": social_media_hours,
            "neg_ratio": neg_ratio,
            "interaction_balance": interaction_balance,
            "positive_interactions_count": positive_interactions,
            "negative_interactions_count": negative_interactions,
            "month": month,
        }

        row_df = pd.DataFrame([row])[feature_cols]
        pred = best_pipe.predict(row_df)[0]

        st.success(f"Predicted stress class: **{pred.upper()}**")
