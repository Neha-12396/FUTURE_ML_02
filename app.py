"""AI-Powered Support Ticket Classification & Priority Management System."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.classifier import predict_ticket, train_models
from utils.dataset_loader import (
    load_csv,
    prepare_dataset,
    suggest_department,
    validate_dataset,
)
from utils.evaluator import (
    business_metric_explanations,
    calculate_metrics,
    classification_report_frame,
    confusion_matrix_frame,
)
from utils.feature_engineering import fit_transform_texts, top_tfidf_terms, word_frequencies
from utils.priority_predictor import enrich_priorities, predict_priority_rule_based
from utils.text_preprocessor import preprocess_series
from utils.visualizations import (
    category_distribution_chart,
    category_priority_heatmap,
    confusion_matrix_chart,
    department_chart,
    generate_business_insights,
    model_comparison_chart,
    priority_distribution_chart,
    trend_chart,
    word_frequency_chart,
)


ROOT = Path(__file__).resolve().parent
SAMPLE_DATASET = ROOT / "dataset" / "sample_support_tickets.csv"
PAGE_TITLE = "AI Support Intelligence"

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --primary: #2563eb; --ink: #0f172a; --muted: #64748b; }
    .stApp { background: #f6f8fc; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a, #172554); }
    [data-testid="stSidebar"] * { color: #f8fafc; }
    .hero {
        padding: 2.2rem; border-radius: 22px; color: white;
        background: linear-gradient(120deg, #0f172a 5%, #1d4ed8 58%, #0ea5e9);
        box-shadow: 0 18px 50px rgba(15, 23, 42, .18); margin-bottom: 1.25rem;
    }
    .hero h1 { font-size: 2.2rem; margin: 0 0 .6rem; }
    .hero p { font-size: 1.05rem; opacity: .88; max-width: 850px; margin: 0; }
    .metric-card, .info-card, .prediction-card {
        background: white; padding: 1.2rem; border-radius: 16px;
        border: 1px solid #e2e8f0; box-shadow: 0 5px 18px rgba(15, 23, 42, .05);
    }
    .metric-label { color: #64748b; font-size: .84rem; font-weight: 650; }
    .metric-value { color: #0f172a; font-size: 1.8rem; font-weight: 800; margin-top: .2rem; }
    .metric-note { color: #94a3b8; font-size: .75rem; }
    .section-label { color: #2563eb; font-weight: 750; letter-spacing: .08em; font-size: .75rem; }
    .priority-high { color: #b91c1c; background: #fee2e2; }
    .priority-medium { color: #b45309; background: #fef3c7; }
    .priority-low { color: #047857; background: #d1fae5; }
    .priority-badge { display: inline-block; padding: .38rem .8rem; border-radius: 999px; font-weight: 800; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e2e8f0; padding: 1rem;
        border-radius: 14px; box-shadow: 0 4px 14px rgba(15,23,42,.04);
    }
    .stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 650; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_sample_data() -> tuple[pd.DataFrame, str]:
    return load_csv(SAMPLE_DATASET)


@st.cache_data(show_spinner="Cleaning ticket text...")
def clean_dataset(dataframe: pd.DataFrame, tokenizer: str, lemmatize: bool, stem: bool) -> pd.DataFrame:
    cleaned = dataframe.copy()
    cleaned["cleaned_text"] = preprocess_series(
        cleaned["ticket_text"],
        tokenizer=tokenizer,
        lemmatize=lemmatize,
        stem=stem,
    )
    return cleaned


@st.cache_resource(show_spinner="Training classification models...")
def train_cached(texts: tuple[str, ...], labels: tuple[str, ...], model_names: tuple[str, ...]):
    return train_models(list(texts), list(labels), list(model_names))


def initialize_state() -> None:
    if "data" not in st.session_state:
        sample, encoding = load_sample_data()
        profile = validate_dataset(sample, encoding)
        prepared = prepare_dataset(sample, profile.mapping)
        st.session_state.data = enrich_priorities(prepared)
        st.session_state.data_source = "Built-in demonstration dataset"
        st.session_state.encoding = encoding
        st.session_state.profile = profile
    st.session_state.setdefault("cleaned_data", None)
    st.session_state.setdefault("training_result", None)
    st.session_state.setdefault("prediction_log", [])


def close_figure(figure) -> None:
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


def render_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="section-label" style="color:#bae6fd">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ensure_cleaned() -> pd.DataFrame:
    if st.session_state.cleaned_data is None:
        st.session_state.cleaned_data = clean_dataset(st.session_state.data, "nltk", False, False)
    return st.session_state.cleaned_data


def ensure_model():
    if st.session_state.training_result is None:
        data = ensure_cleaned()
        st.session_state.training_result = train_cached(
            tuple(data["cleaned_text"]),
            tuple(data["category"]),
            ("Logistic Regression", "Naive Bayes"),
        )
    return st.session_state.training_result


def prediction_panel(ticket_text: str, key_prefix: str) -> None:
    if not ticket_text.strip():
        st.info("Enter a support ticket to start the analysis.")
        return

    try:
        result = ensure_model()
        cleaned = preprocess_series(pd.Series([ticket_text])).iloc[0]
        category, confidence, scores = predict_ticket(result.best_model, cleaned)
        priority = predict_priority_rule_based(ticket_text)
        department = suggest_department(category)

        left, middle, right = st.columns(3)
        with left:
            st.markdown("**Predicted Category**")
            st.markdown(f"### {category}")
            st.progress(min(confidence, 1.0), text=f"{confidence:.1%} confidence")
        with middle:
            badge_class = f"priority-{priority.priority.lower()}"
            st.markdown("**Assigned Priority**")
            st.markdown(
                f'<span class="priority-badge {badge_class}">{priority.priority}</span>',
                unsafe_allow_html=True,
            )
            st.caption(f"Risk score: {priority.risk_score}/100")
        with right:
            st.markdown("**Suggested Department**")
            st.markdown(f"### {department}")
            st.caption(priority.urgency)

        with st.expander("Analysis details", expanded=True):
            st.write(priority.reason)
            score_frame = pd.DataFrame(
                sorted(scores.items(), key=lambda item: item[1], reverse=True),
                columns=["Category", "Confidence"],
            )
            st.dataframe(
                score_frame.style.format({"Confidence": "{:.1%}"}),
                use_container_width=True,
                hide_index=True,
            )

        record = {
            "Ticket Text": ticket_text,
            "Predicted Category": category,
            "Confidence": round(confidence, 4),
            "Priority": priority.priority,
            "Risk Score": priority.risk_score,
            "Suggested Department": department,
        }
        signature = (ticket_text, category, priority.priority)
        existing = {
            (row["Ticket Text"], row["Predicted Category"], row["Priority"])
            for row in st.session_state.prediction_log
        }
        if signature not in existing:
            st.session_state.prediction_log.append(record)
    except Exception as exc:
        st.error(f"Ticket analysis could not be completed: {exc}")


def page_home() -> None:
    render_header(
        "SUPPORT OPERATIONS INTELLIGENCE",
        "AI-Powered Support Ticket Classification System",
        "Automatically classify incoming requests, identify operational risk, route work to the right team, and turn support data into management-ready insight.",
    )
    data = st.session_state.data
    cols = st.columns(4)
    values = [
        ("Total Tickets", f"{len(data):,}", st.session_state.data_source),
        ("Categories", str(data["category"].nunique()), "Detected support queues"),
        ("High Priority", f"{data['priority'].eq('High').mean():.1%}", "Immediate attention"),
        ("Model Status", "Ready" if st.session_state.training_result else "Available", "Train or auto-initialize"),
    ]
    for column, values_for_card in zip(cols, values):
        with column:
            metric_card(*values_for_card)

    st.markdown("### Operations Snapshot")
    left, right = st.columns([1.25, 1])
    with left:
        close_figure(category_distribution_chart(data))
    with right:
        close_figure(priority_distribution_chart(data))

    st.markdown("### Executive Insights")
    for insight in generate_business_insights(data):
        st.info(insight, icon="💡")


def page_upload() -> None:
    render_header(
        "DATA ONBOARDING",
        "Upload & Validate Ticket Data",
        "Import CSV data with automatic encoding detection, smart schema mapping, and immediate quality checks.",
    )
    uploaded = st.file_uploader("Upload a support ticket CSV", type=["csv"])
    if uploaded is not None:
        try:
            with st.spinner("Reading and validating the dataset..."):
                dataframe, encoding = load_csv(uploaded)
                profile = validate_dataset(dataframe, encoding)

            if profile.errors:
                for error in profile.errors:
                    st.error(error)
            else:
                prepared = prepare_dataset(dataframe, profile.mapping)
                prepared = enrich_priorities(prepared)
                st.session_state.data = prepared
                st.session_state.profile = profile
                st.session_state.encoding = encoding
                st.session_state.data_source = uploaded.name
                st.session_state.cleaned_data = None
                st.session_state.training_result = None
                st.success(f"Loaded {len(prepared):,} valid tickets from {uploaded.name}.")
            for warning in profile.warnings:
                st.warning(warning)
        except Exception as exc:
            st.error(f"Unable to process the uploaded file: {exc}")

    data = st.session_state.data
    profile = st.session_state.profile
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{len(data):,}")
    b.metric("Columns", len(data.columns))
    c.metric("Encoding", st.session_state.encoding)
    d.metric("Duplicates", profile.duplicate_count)

    st.markdown("### Detected Column Mapping")
    mapping_frame = pd.DataFrame(
        [{"Standard Field": key, "Detected Column": value} for key, value in profile.mapping.items()]
    )
    st.dataframe(mapping_frame, use_container_width=True, hide_index=True)

    tab_preview, tab_missing = st.tabs(["Dataset Preview", "Missing Value Summary"])
    with tab_preview:
        st.dataframe(data.head(25), use_container_width=True, hide_index=True)
    with tab_missing:
        st.dataframe(profile.missing_values, use_container_width=True, hide_index=True)

    with st.expander("Expected CSV format"):
        st.code("Ticket ID,Ticket Text,Category,Priority,Department,Date", language="text")
        st.caption("Required fields: Ticket Text and Category. Priority, Ticket ID, Department, and Date are optional.")


def page_preprocessing() -> None:
    render_header(
        "NATURAL LANGUAGE PROCESSING",
        "Data Cleaning & NLP Preprocessing",
        "Normalize noisy customer language into consistent, model-ready text using configurable tokenization and linguistic processing.",
    )
    data = st.session_state.data
    left, right, third = st.columns(3)
    tokenizer = left.selectbox("Tokenizer", ["nltk", "spacy"], format_func=str.upper)
    lemmatize = right.toggle("Lemmatization", value=False)
    stem = third.toggle("Porter stemming", value=False)

    if st.button("Run NLP preprocessing", type="primary", use_container_width=True):
        st.session_state.cleaned_data = clean_dataset(data, tokenizer, lemmatize, stem)
        st.session_state.training_result = None
        st.success("Text preprocessing completed.")

    cleaned = ensure_cleaned()
    example_index = st.slider("Example ticket", 0, max(len(cleaned) - 1, 0), 0)
    before, after = st.columns(2)
    with before:
        st.markdown("#### Before Cleaning")
        st.text_area("Original ticket", cleaned.iloc[example_index]["ticket_text"], height=150, disabled=True)
    with after:
        st.markdown("#### After Cleaning")
        st.text_area("Model-ready text", cleaned.iloc[example_index]["cleaned_text"], height=150, disabled=True)

    st.markdown("### Processed Dataset")
    st.dataframe(
        cleaned[["ticket_id", "ticket_text", "cleaned_text", "category", "priority"]].head(30),
        use_container_width=True,
        hide_index=True,
    )


def page_features() -> None:
    render_header(
        "FEATURE ENGINEERING",
        "TF-IDF & Support Language Analysis",
        "Convert cleaned tickets into weighted numerical features and inspect the language patterns driving support demand.",
    )
    data = ensure_cleaned()
    try:
        vectorizer, matrix = fit_transform_texts(data["cleaned_text"], max_features=5000)
        top_terms = top_tfidf_terms(vectorizer, matrix, 20)
        frequencies = word_frequencies(data["cleaned_text"], 20)

        a, b, c = st.columns(3)
        a.metric("Vocabulary Size", f"{len(vectorizer.vocabulary_):,}")
        b.metric("Ticket Features", f"{matrix.shape[1]:,}")
        c.metric("Corpus Density", f"{matrix.nnz / (matrix.shape[0] * matrix.shape[1]):.2%}")

        left, right = st.columns(2)
        with left:
            close_figure(word_frequency_chart(frequencies))
        with right:
            st.markdown("#### Top TF-IDF Keywords")
            st.dataframe(
                top_terms.style.format({"TF-IDF Score": "{:.4f}"}),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("### Top Support Issues by Category")
        issue_rows = []
        for category, group in data.groupby("category"):
            terms = word_frequencies(group["cleaned_text"], 5)
            issue_rows.append({"Category": category, "Frequent Terms": ", ".join(terms["Term"])})
        st.dataframe(pd.DataFrame(issue_rows), use_container_width=True, hide_index=True)

        try:
            from wordcloud import WordCloud

            cloud = WordCloud(width=1200, height=400, background_color="white", colormap="Blues").generate(
                " ".join(data["cleaned_text"])
            )
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.imshow(cloud, interpolation="bilinear")
            ax.axis("off")
            ax.set_title("Support Ticket Word Cloud")
            close_figure(fig)
        except ImportError:
            st.info("Install the optional `wordcloud` package to enable the word cloud.")
    except ValueError as exc:
        st.error(f"Feature engineering failed: {exc}")


def page_training() -> None:
    render_header(
        "MACHINE LEARNING",
        "Train & Compare Classification Models",
        "Benchmark multiple supervised algorithms using an 80/20 split and select the strongest model by weighted F1 score.",
    )
    data = ensure_cleaned()
    selected = st.multiselect(
        "Models",
        ["Logistic Regression", "Naive Bayes", "Linear SVM", "Random Forest"],
        default=["Logistic Regression", "Naive Bayes"],
    )
    if st.button("Train selected models", type="primary", use_container_width=True):
        if not selected:
            st.warning("Select at least one model.")
        else:
            try:
                st.session_state.training_result = train_cached(
                    tuple(data["cleaned_text"]),
                    tuple(data["category"]),
                    tuple(selected),
                )
                st.success("Model training completed successfully.")
            except Exception as exc:
                st.error(f"Training failed: {exc}")

    result = st.session_state.training_result
    if result:
        st.success(f"Production candidate: {result.best_model_name}")
        display = result.comparison.copy()
        numeric = ["Accuracy", "Precision", "Recall", "F1 Score"]
        st.dataframe(display.style.format({column: "{:.2%}" for column in numeric}), use_container_width=True)
        close_figure(model_comparison_chart(result.comparison))
    else:
        st.info("No model has been trained in this session.")


def page_classification() -> None:
    render_header(
        "INTELLIGENT ROUTING",
        "Ticket Classification",
        "Classify individual customer requests, review confidence, and recommend the right operational destination.",
    )
    example = "The payment gateway is failing and customers cannot complete checkout."
    ticket = st.text_area("Ticket text", value=example, height=150, key="classification_text")
    if st.button("Classify Ticket", type="primary", use_container_width=True):
        prediction_panel(ticket, "classification")


def page_priority() -> None:
    render_header(
        "RISK & URGENCY",
        "Priority Prediction",
        "Apply transparent operational rules to identify outages, payment failures, security risks, customer impact, and routine requests.",
    )
    ticket = st.text_area(
        "Ticket text",
        value="Production server is down and all customers are blocked.",
        height=150,
        key="priority_text",
    )
    if st.button("Assess Priority", type="primary", use_container_width=True):
        result = predict_priority_rule_based(ticket)
        badge_class = f"priority-{result.priority.lower()}"
        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="metric-label">ASSIGNED PRIORITY</div>
                <h2><span class="priority-badge {badge_class}">{result.priority}</span></h2>
                <p><strong>Risk level:</strong> {result.risk_score}/100</p>
                <p><strong>Response urgency:</strong> {result.urgency}</p>
                <p><strong>Decision basis:</strong> {result.reason}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(result.risk_score / 100, text="Operational risk score")

    st.markdown("### Priority Decision Framework")
    framework = pd.DataFrame(
        [
            ["High", "Outage, payment failure, security risk, broad customer impact", "0-2 hours"],
            ["Medium", "Functional errors, account locks, delayed refunds, complaints", "4-8 hours"],
            ["Low", "How-to requests, password resets, information and profile updates", "Within 24 hours"],
        ],
        columns=["Priority", "Typical Signals", "Target Response"],
    )
    st.dataframe(framework, use_container_width=True, hide_index=True)


def page_analytics() -> None:
    render_header(
        "MANAGEMENT DASHBOARD",
        "Support Analytics",
        "Monitor demand, priority exposure, issue concentration, team workload, and ticket trends through an executive operations view.",
    )
    data = st.session_state.data
    total = len(data)
    high = int(data["priority"].eq("High").sum())
    a, b, c, d = st.columns(4)
    a.metric("Ticket Volume", f"{total:,}")
    b.metric("High Priority", f"{high:,}", f"{high / max(total, 1):.1%} of volume")
    c.metric("Top Category", data["category"].mode().iloc[0])
    d.metric("Departments", data["department"].nunique())

    for insight in generate_business_insights(data):
        st.info(insight, icon="📌")

    left, right = st.columns(2)
    with left:
        close_figure(category_distribution_chart(data))
    with right:
        close_figure(priority_distribution_chart(data))

    left, right = st.columns(2)
    with left:
        close_figure(department_chart(data))
    with right:
        close_figure(category_priority_heatmap(data))

    if "date" in data and data["date"].notna().any():
        close_figure(trend_chart(data))
    else:
        st.info("Add a Date column to enable daily and weekly ticket trend analysis.")

    st.markdown("### Complaint & Issue Breakdown")
    category_filter = st.selectbox("Analyze category", sorted(data["category"].unique()))
    subset = data[data["category"] == category_filter]
    terms = word_frequencies(preprocess_series(subset["ticket_text"]), 12)
    close_figure(word_frequency_chart(terms))


def page_evaluation() -> None:
    render_header(
        "QUALITY ASSURANCE",
        "Model Evaluation",
        "Evaluate routing quality with technical metrics and business-friendly explanations of model performance.",
    )
    try:
        result = ensure_model()
        metrics = calculate_metrics(result.y_test, result.y_pred)
        explanations = business_metric_explanations()
        columns = st.columns(4)
        for column, (name, value) in zip(columns, metrics.items()):
            with column:
                st.metric(name, f"{value:.1%}")
                st.caption(explanations[name])

        matrix = confusion_matrix_frame(result.y_test, result.y_pred)
        left, right = st.columns([1.1, 1])
        with left:
            close_figure(confusion_matrix_chart(matrix))
        with right:
            st.markdown("#### Classification Report")
            report = classification_report_frame(result.y_test, result.y_pred)
            st.dataframe(report, use_container_width=True)

        close_figure(model_comparison_chart(result.comparison))
        st.info(
            f"Business interpretation: {result.best_model_name} correctly routes "
            f"{metrics['Accuracy']:.1%} of held-out tickets. Review confusion pairs before production deployment."
        )
    except Exception as exc:
        st.error(f"Evaluation is unavailable: {exc}")


def page_realtime() -> None:
    render_header(
        "LIVE DECISION SUPPORT",
        "Real-Time Ticket Analyzer",
        "Receive an instant category, priority, confidence score, risk assessment, and routing recommendation in one operational view.",
    )
    ticket = st.text_area(
        "Incoming ticket",
        placeholder="Paste or type the customer's message here...",
        height=180,
        key="realtime_text",
    )
    analyze = st.button("Analyze Incoming Ticket", type="primary", use_container_width=True)
    if analyze:
        prediction_panel(ticket, "realtime")


def analytics_report_text(data: pd.DataFrame) -> str:
    lines = [
        "AI-POWERED SUPPORT TICKET ANALYTICS REPORT",
        "=" * 52,
        f"Total tickets: {len(data)}",
        f"Categories: {data['category'].nunique()}",
        f"High-priority tickets: {data['priority'].eq('High').sum()}",
        "",
        "MANAGEMENT INSIGHTS",
    ]
    lines.extend(f"- {insight}" for insight in generate_business_insights(data))
    lines.extend(["", "CATEGORY DISTRIBUTION", data["category"].value_counts().to_string()])
    lines.extend(["", "PRIORITY DISTRIBUTION", data["priority"].value_counts().to_string()])
    return "\n".join(lines)


def page_downloads() -> None:
    render_header(
        "REPORTING & EXPORTS",
        "Download Reports",
        "Export model-ready data, classification output, live prediction history, and management analytics for downstream workflows.",
    )
    data = st.session_state.data
    cleaned = ensure_cleaned()
    left, right = st.columns(2)
    with left:
        st.markdown("#### Cleaned Dataset")
        st.caption("Standardized records with NLP-cleaned ticket text.")
        st.download_button(
            "Download cleaned dataset CSV",
            cleaned.to_csv(index=False).encode("utf-8"),
            "cleaned_support_tickets.csv",
            "text/csv",
            use_container_width=True,
        )

        st.markdown("#### Analytics Report")
        st.caption("Portable management summary in plain text.")
        st.download_button(
            "Download analytics report",
            analytics_report_text(data).encode("utf-8"),
            "support_analytics_report.txt",
            "text/plain",
            use_container_width=True,
        )
    with right:
        st.markdown("#### Classification Results")
        try:
            result = ensure_model()
            results = pd.DataFrame(
                {
                    "Ticket Text": result.x_test.values,
                    "Actual Category": result.y_test.values,
                    "Predicted Category": result.y_pred,
                }
            )
            results["Correct"] = results["Actual Category"] == results["Predicted Category"]
            st.download_button(
                "Download classification results CSV",
                results.to_csv(index=False).encode("utf-8"),
                "classification_results.csv",
                "text/csv",
                use_container_width=True,
            )
        except Exception as exc:
            st.warning(f"Train a model to enable classification exports: {exc}")

        st.markdown("#### Live Prediction Results")
        prediction_data = pd.DataFrame(st.session_state.prediction_log)
        if prediction_data.empty:
            st.info("Analyze at least one live ticket to create this report.")
        else:
            st.download_button(
                "Download prediction results CSV",
                prediction_data.to_csv(index=False).encode("utf-8"),
                "ticket_prediction_results.csv",
                "text/csv",
                use_container_width=True,
            )
            st.dataframe(prediction_data, use_container_width=True, hide_index=True)


initialize_state()

PAGES = {
    "🏠 Home": page_home,
    "📂 Upload Dataset": page_upload,
    "🧹 NLP Preprocessing": page_preprocessing,
    "⚙️ Feature Engineering": page_features,
    "🤖 Model Training": page_training,
    "🎫 Ticket Classification": page_classification,
    "🚨 Priority Prediction": page_priority,
    "📊 Analytics Dashboard": page_analytics,
    "📈 Model Evaluation": page_evaluation,
    "⚡ Real-Time Analyzer": page_realtime,
    "⬇️ Download Reports": page_downloads,
}

with st.sidebar:
    st.markdown("## Support Intelligence")
    st.caption("AI Operations Console")
    st.markdown("---")
    selected_page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.markdown("---")
    st.caption(f"Data: {st.session_state.data_source}")
    st.caption(f"{len(st.session_state.data):,} active records")
    if st.session_state.training_result:
        st.success(f"Model: {st.session_state.training_result.best_model_name}")
    else:
        st.info("Model initializes on demand")

try:
    PAGES[selected_page]()
except Exception as exc:
    st.error("The requested page encountered an unexpected problem.")
    st.exception(exc)

st.markdown("---")
st.caption("AI-Powered Support Ticket Classification & Priority Management System | Portfolio Edition")
