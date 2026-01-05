import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="Random Forest Classifier", layout="wide")

st.title("🌲 Random Forest Classification App")
st.write("Upload a CSV file, choose the target column, and train a Random Forest model.")

# -------------------------------------------------
# Upload CSV
# -------------------------------------------------
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Dataset Preview")
    st.dataframe(df.head())

    # -------------------------------------------------
    # Target column selection
    # -------------------------------------------------
    target_column = st.selectbox(
        "Select Target Column (Label)",
        df.columns
    )

    if target_column:
        X = df.drop(columns=[target_column])
        y = df[target_column]

        # -------------------------------------------------
        # Encode categorical columns
        # -------------------------------------------------
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == "object":
                X[col] = encoder.fit_transform(X[col])

        if y.dtype == "object":
            y = encoder.fit_transform(y)

        # -------------------------------------------------
        # Train-test split
        # -------------------------------------------------
        test_size = st.slider("Test Size", 0.1, 0.5, 0.2)
        random_state = st.number_input("Random State", value=42)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # -------------------------------------------------
        # Model parameters
        # -------------------------------------------------
        st.subheader("⚙️ Model Parameters")

        n_estimators = st.slider("Number of Trees", 50, 300, 100)
        max_depth = st.slider("Max Depth", 2, 50, 10)

        # -------------------------------------------------
        # Train model
        # -------------------------------------------------
        if st.button("Train Random Forest"):
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state
            )

            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)

            st.success(f"✅ Model Trained Successfully!")
            st.metric("Accuracy", f"{acc:.2f}")

            st.subheader("📊 Classification Report")
            st.text(classification_report(y_test, y_pred))

            # -------------------------------------------------
            # Feature importance
            # -------------------------------------------------
            st.subheader("🌟 Feature Importance")

            importance_df = pd.DataFrame({
                "Feature": X.columns,
                "Importance": model.feature_importances_
            }).sort_values(by="Importance", ascending=False)

            st.dataframe(importance_df)
