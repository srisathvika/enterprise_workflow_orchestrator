
import streamlit as st
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import DATASET_ID, DATASET_CONFIG, TRAIN_LIMIT, TEST_LIMIT
from src.data import stream_split
from src.agents import run


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Enterprise Workflow Orchestrator",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Multi-Agent Enterprise Workflow Orchestrator")

st.caption(
    "CN7050 Intelligent Systems | Remote Hugging Face Streaming "
    "| Random Forest + Local Ollama LLM"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "tr" not in st.session_state:
    st.session_state.tr = None

if "te" not in st.session_state:
    st.session_state.te = None

if "result" not in st.session_state:
    st.session_state.result = None


# --------------------------------------------------
# SIDEBAR: DATASET CONFIGURATION
# --------------------------------------------------

with st.sidebar:

    st.header("Dataset Configuration")

    st.write(f"**Dataset:** {DATASET_ID}")
    st.write(f"**Configuration:** {DATASET_CONFIG}")

    st.divider()

    ntr = st.number_input(
        "Training rows to stream",
        min_value=500,
        max_value=30000,
        value=TRAIN_LIMIT,
        step=500
    )

    nte = st.number_input(
        "Testing rows to strea›m",
        min_value=200,
        max_value=5000,
        value=TEST_LIMIT,
        step=200
    )

    if st.button("Stream Train and Test Samples", use_container_width=True):

        try:
            with st.spinner("Streaming dataset samples from Hugging Face..."):

                st.session_state.tr = stream_split("train", int(ntr))
                st.session_state.te = stream_split("test", int(nte))

                st.session_state.result = None

            st.success("Dataset samples loaded successfully!")

        except Exception as e:
            st.error(f"Dataset streaming error: {e}")

    st.divider()

    st.caption(
        "The application streams bounded samples. "
        "It does not intentionally download the complete dataset."
    )

    st.markdown(
        "[Open Hugging Face Dataset](https://huggingface.co/datasets/ma-pmo/jira-release-slip)"
    )


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

tr = st.session_state.tr
te = st.session_state.te


if tr is None or te is None:

    st.info(
        "Please stream the training and testing samples "
        "using the sidebar to begin."
    )

else:

    # ----------------------------------------------
    # DATASET OVERVIEW
    # ----------------------------------------------

    st.header("1. Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Rows", f"{len(tr):,}")
    c2.metric("Testing Rows", f"{len(te):,}")
    c3.metric("Dataset Columns", len(tr.columns))

    with st.expander("Inspect Dataset Sample"):

        st.dataframe(
            tr.head(15),
            use_container_width=True
        )

        st.write("Dataset columns:")
        st.write(list(tr.columns))

    st.divider()

    # ----------------------------------------------
    # MANAGER REQUEST
    # ----------------------------------------------

    st.header("2. Enterprise Manager Request")

    request = st.text_area(
        "Enter the business request",
        value=(
            "Review release-delay risks, workload bottlenecks "
            "and recommended actions before the next release."
        ),
        height=100
    )

    run_workflow = st.button(
        "Run Five-Agent Workflow",
        type="primary",
        use_container_width=True
    )

    if run_workflow:

        try:
            with st.spinner(
                "Running agents and training the Random Forest model..."
            ):

                st.session_state.result = run(request, tr, te)

            st.success("Five-agent workflow execution completed!")

        except Exception as e:
            st.error(f"Workflow execution error: {e}")

    r = st.session_state.result


    # --------------------------------------------------
    # AGENT WORKFLOW
    # --------------------------------------------------

    if r:

        st.divider()
        st.header("3. Multi-Agent Workflow Execution")

        st.caption(
            "Each agent performs a specific task and passes its "
            "output to the next stage of the workflow."
        )

        agents = [
            ("1. Request Understanding Agent", "understanding"),
            ("2. Random Forest Risk Analysis Agent", "risk"),
            ("3. Resource Allocation Agent", "capacity"),
            ("4. Action Planning Agent", "plan"),
            ("5. Supervisor Agent", "supervisor")
        ]

        for title, key in agents:

            with st.expander(title, expanded=True):

                agent_output = r.get(key)

                if isinstance(agent_output, dict):

                    st.json(agent_output)

                elif isinstance(agent_output, (list, tuple)):

                    st.write(agent_output)

                else:

                    st.markdown(str(agent_output))

        st.divider()


        # --------------------------------------------------
        # RANDOM FOREST RESULTS
        # --------------------------------------------------

        risk = r.get("risk", {})
        metrics = risk.get("metrics", {})

        st.header("4. Random Forest Model Evaluation")

        if metrics:

            metric_names = [
                ("Accuracy", "accuracy"),
                ("Precision", "precision"),
                ("Recall", "recall"),
                ("F1-Score", "f1"),
                ("ROC-AUC", "roc_auc")
            ]

            columns = st.columns(5)

            for column, (label, key) in zip(columns, metric_names):

                value = metrics.get(key)

                column.metric(
                    label,
                    "N/A" if value is None else f"{value:.3f}"
                )

            st.caption(
                "Metrics are calculated on the bounded test sample."
            )

            # ------------------------------------------
            # CONFUSION MATRIX
            # ------------------------------------------

            st.subheader("Confusion Matrix")

            cm = metrics.get("confusion_matrix_labels_0_1")

            if cm is not None:

                cm_df = pd.DataFrame(
                    cm,
                    index=["Actual: No Slip (0)", "Actual: Slip (1)"],
                    columns=["Predicted: No Slip (0)", "Predicted: Slip (1)"]
                )

                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=["Predicted: No Slip", "Predicted: Slip"],
                        y=["Actual: No Slip", "Actual: Slip"],
                        colorscale="Blues",
                        text=cm,
                        texttemplate="%{text}",
                        textfont={"size": 18},
                        showscale=True
                    )
                )

                fig_cm.update_layout(
                    title="Actual vs Predicted Classifications",
                    xaxis_title="Predicted Class",
                    yaxis_title="Actual Class",
                    height=400
                )

                st.plotly_chart(
                    fig_cm,
                    use_container_width=True
                )

                st.dataframe(cm_df, use_container_width=True)

            # ------------------------------------------
            # FEATURE IMPORTANCE
            # ------------------------------------------

            st.subheader("Top Feature Importance")

            importance = risk.get("top_feature_importance", [])

            if importance:

                importance_df = pd.DataFrame(importance)

                importance_df = importance_df.sort_values(
                    "importance",
                    ascending=True
                )

                fig_features = px.bar(
                    importance_df,
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="Most Influential Features in Release-Slip Prediction",
                    labels={
                        "importance": "Feature Importance",
                        "feature": "Feature"
                    },
                    text="importance"
                )

                fig_features.update_traces(
                    texttemplate="%{text:.3f}",
                    textposition="outside"
                )

                fig_features.update_layout(
                    height=550,
                    yaxis={"title": ""},
                    xaxis={"title": "Importance"}
                )

                st.plotly_chart(
                    fig_features,
                    use_container_width=True
                )

                st.dataframe(
                    importance_df.sort_values(
                        "importance",
                        ascending=False
                    ),
                    use_container_width=True
                )

            # ------------------------------------------
            # COHORT RISK
            # ------------------------------------------

            st.subheader("Release Risk Summary")

            risk_col1, risk_col2 = st.columns(2)

            slip_rate = risk.get(
                "predicted_slip_rate_in_test_sample"
            )

            risk_col1.metric(
                "Predicted Slip Rate in Test Sample",
                "N/A" if slip_rate is None else f"{slip_rate:.2%}"
            )

            risk_col2.metric(
                "Overall Risk Level",
                risk.get("risk_level", "Unavailable")
            )

            st.warning(
                risk.get(
                    "warning",
                    "This is a cohort-level risk summary, not an individual issue prediction."
                )
            )

        else:

            st.warning("Model evaluation metrics are not available.")


        # --------------------------------------------------
        # SUPERVISOR APPROVAL
        # --------------------------------------------------

        st.divider()

        st.header("5. Human Approval and Supervision")

        supervisor = r.get("supervisor", {})

        if isinstance(supervisor, dict):

            status = supervisor.get("status", "Unknown")

            if supervisor.get("approval_required"):

                st.warning(f"Approval status: {status}")

            else:

                st.info(f"Supervisor status: {status}")

            st.info(
                "This is a coursework prototype. "
                "No real Jira, Slack, GitHub or enterprise action is executed."
            )

            st.json(supervisor)

        else:

            st.write(supervisor)


        # --------------------------------------------------
        # DOWNLOAD RESULTS
        # --------------------------------------------------

        st.divider()

        st.header("6. Export Workflow Results")

        results_json = json.dumps(
            r,
            indent=2,
            default=str
        )

        st.download_button(
            label="Download Workflow Results (JSON)",
            data=results_json,
            file_name="workflow_results.json",
            mime="application/json",
            use_container_width=True
        )

        st.success(
            "Workflow results are ready for inspection and documentation."
        )
