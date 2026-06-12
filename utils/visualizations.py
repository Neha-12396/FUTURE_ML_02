"""Consistent charts and automated support analytics insights."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PALETTE = ["#2563EB", "#14B8A6", "#F59E0B", "#EF4444", "#8B5CF6", "#64748B"]
PRIORITY_COLORS = {"High": "#EF4444", "Medium": "#F59E0B", "Low": "#10B981"}


def _style():
    sns.set_theme(style="whitegrid", font_scale=0.95)


def category_distribution_chart(dataframe: pd.DataFrame):
    _style()
    counts = dataframe["category"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.plot(kind="barh", ax=ax, color=PALETTE[: len(counts)])
    ax.set(title="Ticket Category Distribution", xlabel="Tickets", ylabel="")
    fig.tight_layout()
    return fig


def priority_distribution_chart(dataframe: pd.DataFrame):
    _style()
    counts = dataframe["priority"].value_counts().reindex(["High", "Medium", "Low"]).dropna()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=[PRIORITY_COLORS.get(label, "#64748B") for label in counts.index],
        wedgeprops={"linewidth": 2, "edgecolor": "white"},
    )
    ax.set_title("Priority Distribution")
    fig.tight_layout()
    return fig


def word_frequency_chart(frequencies: pd.DataFrame):
    _style()
    plot_data = frequencies.sort_values("Frequency")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=plot_data, x="Frequency", y="Term", ax=ax, color=PALETTE[0])
    ax.set_title("Most Frequent Support Terms")
    fig.tight_layout()
    return fig


def model_comparison_chart(comparison: pd.DataFrame):
    _style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=comparison, x="Model", y="Accuracy", ax=ax, color=PALETTE[0])
    ax.set_ylim(0, 1)
    ax.set_title("Model Accuracy Comparison")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return fig


def confusion_matrix_chart(matrix: pd.DataFrame):
    _style()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set(title="Confusion Matrix", xlabel="Predicted Category", ylabel="Actual Category")
    fig.tight_layout()
    return fig


def department_chart(dataframe: pd.DataFrame):
    _style()
    counts = dataframe["department"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.plot(kind="barh", ax=ax, color=PALETTE[1])
    ax.set(title="Department-wise Ticket Volume", xlabel="Tickets", ylabel="")
    fig.tight_layout()
    return fig


def trend_chart(dataframe: pd.DataFrame):
    _style()
    dated = dataframe.dropna(subset=["date"]).copy()
    dated["period"] = dated["date"].dt.to_period("D").dt.to_timestamp()
    trend = dated.groupby("period").size()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(trend.index, trend.values, marker="o", color=PALETTE[0], linewidth=2)
    ax.fill_between(trend.index, trend.values, alpha=0.12, color=PALETTE[0])
    ax.set(title="Daily Ticket Trend", xlabel="", ylabel="Tickets")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def category_priority_heatmap(dataframe: pd.DataFrame):
    _style()
    table = pd.crosstab(dataframe["category"], dataframe["priority"])
    table = table.reindex(columns=["High", "Medium", "Low"], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(table, annot=True, fmt="d", cmap="YlOrRd", ax=ax)
    ax.set(title="Category and Priority Heatmap", xlabel="Priority", ylabel="Category")
    fig.tight_layout()
    return fig


def generate_business_insights(dataframe: pd.DataFrame) -> list[str]:
    """Generate plain-language management insights from available data."""
    insights: list[str] = []
    total = max(len(dataframe), 1)

    if "category" in dataframe and not dataframe.empty:
        category_counts = dataframe["category"].value_counts()
        top_category = category_counts.index[0]
        share = category_counts.iloc[0] / total * 100
        insights.append(f"{top_category} issues represent {share:.1f}% of all support requests.")

    if {"category", "priority"}.issubset(dataframe.columns):
        high = dataframe.assign(is_high=dataframe["priority"].eq("High"))
        rates = high.groupby("category")["is_high"].mean().sort_values(ascending=False)
        if not rates.empty:
            insights.append(
                f"{rates.index[0]} tickets have the highest high-priority rate at {rates.iloc[0] * 100:.1f}%."
            )

    if "priority" in dataframe:
        high_share = dataframe["priority"].eq("High").mean() * 100
        insights.append(f"{high_share:.1f}% of current ticket volume requires high-priority handling.")

    if "department" in dataframe and not dataframe.empty:
        department = dataframe["department"].value_counts().index[0]
        insights.append(f"{department} currently receives the largest share of routed tickets.")

    return insights
