"""Train a simple model to predict `price_range` from survey features.

Produces: model_pipeline.joblib in the project root.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
import os


def load_data(path="survey_results.csv"):
    df = pd.read_csv(path)
    # Keep only rows with non-null price_range
    df = df.dropna(subset=["price_range"]) 
    return df


def build_pipeline(cat_features, num_features):
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    num_pipe = StandardScaler()

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_features),
            ("cat", cat_pipe, cat_features),
        ],
        remainder="drop",
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    return pipe


def main():
    df = load_data("survey_results.csv")

    # features used in the Streamlit app
    feature_cols = [
        "age",
        "gender",
        "zone",
        "occupation",
        "income_levels",
        "consume_frequency(weekly)",
        "current_brand",
        "preferable_consumption_size",
        "awareness_of_other_brands",
        "reasons_for_choosing_brands",
        "flavor_preference",
        "purchase_channel",
        "packaging_preference",
        "health_concerns",
        "typical_consumption_situations",
    ]

    # Some CSV column names have parentheses or spaces - ensure they exist
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].copy()
    y = df["price_range"].astype(str).copy()

    # Simple cleaning: fillna for categorical
    for c in X.select_dtypes(include=["object"]).columns:
        X[c] = X[c].fillna("<UNK>")

    # numeric features
    num_features = [c for c in available if X[c].dtype.kind in "fi"]
    cat_features = [c for c in available if c not in num_features]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipe = build_pipeline(cat_features, num_features)
    pipe.fit(X_train, y_train)

    acc = pipe.score(X_test, y_test)
    print(f"Validation accuracy: {acc:.3f}")

    out_path = "model_pipeline.joblib"
    joblib.dump(pipe, out_path)
    print(f"Saved model pipeline to {out_path}")


if __name__ == "__main__":
    main()
