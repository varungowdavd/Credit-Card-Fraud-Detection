from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

from src.predict import (
    predict_transaction,
    load_model,
    MODEL_NAMES
)

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- CSS ----------------

st.markdown("""
<style>

.stApp {
    background-color: #0f172a;
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 15px;
    padding: 20px;
}

h1, h2, h3 {
    color: #38bdf8 !important;
}

.stButton > button {
    background-color: #0284c7;
    color: white;
    border-radius: 8px;
    border: none;
    width: 100%;
}

</style>
""", unsafe_allow_html=True)


# ---------------- DATA ----------------

@st.cache_data
def load_data():

    return pd.read_csv(
        BASE_DIR / "data" / "creditcard.csv"
    )


@st.cache_data
def load_results():

    return pd.read_csv(
        BASE_DIR / "model_results.csv"
    )


df = load_data()
results = load_results()

model_labels = {
    "logistic_regression": "Logistic Regression",
    "logistic_regression_smote": "Logistic Regression + SMOTE",
    "random_forest": "Random Forest",
    "random_forest_smote": "Random Forest + SMOTE"
}

# ---------------- SIDEBAR ----------------

st.sidebar.title("🛡️ FraudShield AI")

st.sidebar.caption(
    "Intelligent Transaction Monitoring"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Transaction Analytics",
        "Fraud Detection",
        "Model Performance",
        "Batch Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning | Python | SMOTE"
)

st.sidebar.caption(
    "Developed by Varun Gowda"
)


# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.title("🛡️ FraudShield AI")

    st.subheader(
        "Credit Card Fraud Detection System"
    )

    st.write(
        "A machine learning system designed to identify "
        "potentially fraudulent credit card transactions."
    )

    total = len(df)
    fraud = int(df["Class"].sum())
    normal = total - fraud

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Transactions",
        f"{total:,}"
    )

    c2.metric(
        "Normal Transactions",
        f"{normal:,}"
    )

    c3.metric(
        "Fraud Transactions",
        f"{fraud:,}"
    )

    c4.metric(
        "Fraud Rate",
        f"{fraud / total * 100:.3f}%"
    )

    st.divider()

    left, right = st.columns(2)

    distribution = pd.DataFrame({
        "Type": ["Normal", "Fraud"],
        "Transactions": [normal, fraud]
    })

    fig = px.pie(
        distribution,
        names="Type",
        values="Transactions",
        hole=0.55,
        color="Type",
        color_discrete_map={
            "Normal": "#22c55e",
            "Fraud": "#ef4444"
        },
        template="plotly_dark",
        title="Transaction Distribution"
    )

    left.plotly_chart(
        fig,
        use_container_width=True
    )

    with right:

        st.subheader("System Features")

        st.success("Machine Learning Classification")
        st.success("Class Imbalance Handling")
        st.success("Individual Fraud Prediction")
        st.success("Batch Transaction Processing")
        st.success("Interactive Model Evaluation")


# ---------------- ANALYTICS ----------------

elif page == "Transaction Analytics":

    st.title("📊 Transaction Analytics")

    analytics_df = df.copy()

    analytics_df["Transaction Type"] = (
        analytics_df["Class"].map({
            0: "Normal",
            1: "Fraud"
        })
    )

    fig = px.histogram(
        analytics_df,
        x="Amount",
        color="Transaction Type",
        nbins=80,
        log_y=True,
        template="plotly_dark",
        title="Transaction Amount Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    fig2 = px.box(
        analytics_df,
        x="Transaction Type",
        y="Amount",
        color="Transaction Type",
        template="plotly_dark",
        title="Transaction Amount Comparison"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader("Transaction Statistics")

    st.dataframe(
        analytics_df.groupby(
            "Transaction Type"
        )["Amount"].agg(
            ["count", "mean", "median", "min", "max"]
        ),
        use_container_width=True
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )


# ---------------- FRAUD DETECTION ----------------

elif page == "Fraud Detection":

    st.title("🔍 Fraud Detection")

    selected_model = st.selectbox(
        "Select Machine Learning Model",
        MODEL_NAMES,
        index=2,
        format_func=lambda x: model_labels[x]
    )

    sample_type = st.radio(
        "Select Transaction Type",
        [
            "Normal Sample",
            "Fraud Sample",
            "Custom Transaction"
        ]
    )

    features = [
        f"V{i}" for i in range(1, 29)
    ] + ["Amount"]

    if sample_type == "Normal Sample":

        sample = df[df["Class"] == 0].iloc[0]

    elif sample_type == "Fraud Sample":

        sample = df[df["Class"] == 1].iloc[0]

    else:

        sample = pd.Series({
            feature: 0.0
            for feature in features
        })

    transaction = {}

    st.subheader("Transaction Details")

    st.caption(
        "V1–V28 are anonymized PCA features, "
        "not ordinary credit card details."
    )

    transaction["Amount"] = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=float(sample["Amount"]),
        step=1.0
    )

    with st.expander("Transaction Features (V1–V28)"):

        columns = st.columns(4)

        for i in range(1, 29):

            feature = f"V{i}"

            transaction[feature] = (
                columns[(i - 1) % 4].number_input(
                    feature,
                    value=float(sample[feature]),
                    format="%.6f",
                    key=f"{sample_type}_{feature}"
                )
            )

    if st.button("Analyze Transaction"):

        result = predict_transaction(
            transaction,
            selected_model
        )

        st.divider()

        if result["prediction"] == 1:

            st.error(
                "🚨 Potential Fraud Detected"
            )

        else:

            st.success(
                "✅ Normal Transaction Predicted"
            )

        st.metric(
            "Model Fraud Score",
            f"{result['fraud_probability'] * 100:.2f}%"
        )

        st.progress(
            result["fraud_probability"]
        )

        st.caption(
            "The model score is not a calibrated "
            "real-world fraud probability."
        )


# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.title("📈 Model Performance")

    display_results = results.copy()

    display_results["Model"] = (
        display_results["Model"].map(model_labels)
    )

    st.dataframe(
        display_results.style.format({
            column: "{:.2%}"
            for column in display_results.columns
            if column != "Model"
        }),
        use_container_width=True
    )

    metric = st.selectbox(
        "Select Evaluation Metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC AUC",
            "Average Precision"
        ],
        index=3
    )

    fig = px.bar(
        display_results,
        x="Model",
        y=metric,
        color="Model",
        template="plotly_dark",
        title=f"Model Comparison: {metric}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Confusion Matrices")

    columns = st.columns(2)

    for i, model_name in enumerate(MODEL_NAMES):

        image_path = (
            BASE_DIR / "images" /
            f"{model_name}_confusion_matrix.png"
        )

        if image_path.exists():

            columns[i % 2].image(
                str(image_path),
                caption=model_labels[model_name]
            )


# ---------------- BATCH PREDICTION ----------------

elif page == "Batch Prediction":

    st.title("📁 Batch Transaction Prediction")

    selected_model = st.selectbox(
        "Select Model",
        MODEL_NAMES,
        index=2,
        format_func=lambda x: model_labels[x]
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    sample_csv = df.head(10).drop(
        columns=["Class", "Time"]
    )

    st.download_button(
        "Download Sample CSV",
        sample_csv.to_csv(index=False),
        file_name="sample_transactions.csv",
        mime="text/csv"
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(uploaded_file)

            st.dataframe(
                batch_df.head(),
                use_container_width=True
            )

            model, scaler, features = load_model(
                selected_model
            )

            missing = [
                feature for feature in features
                if feature not in batch_df.columns
            ]

            if missing:

                st.error(
                    f"Missing columns: {missing}"
                )

            elif st.button("Analyze All Transactions"):

                with st.spinner("Analyzing transactions..."):

                    X = batch_df[features].apply(
                        pd.to_numeric,
                        errors="raise"
                    ).copy()

                    if X.isnull().any().any():
                        raise ValueError(
                            "Missing transaction values"
                        )

                    X["Amount"] = scaler.transform(
                        X[["Amount"]]
                    ).ravel()

                    output = batch_df.copy()

                    output["Prediction"] = (
                        model.predict(X)
                    )

                    output["Fraud Score"] = (
                        model.predict_proba(X)[:, 1]
                    )

                    output["Status"] = (
                        output["Prediction"].map({
                            0: "Normal",
                            1: "Potential Fraud"
                        })
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Total",
                        len(output)
                    )

                    c2.metric(
                        "Normal",
                        int(
                            (output["Prediction"] == 0).sum()
                        )
                    )

                    c3.metric(
                        "Potential Fraud",
                        int(
                            (output["Prediction"] == 1).sum()
                        )
                    )

                    st.dataframe(
                        output,
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Prediction Results",
                        output.to_csv(index=False),
                        file_name="fraud_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(str(error))