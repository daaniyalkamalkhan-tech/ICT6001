"""Draw the report figures from results/ tables.

Run:  python scripts/make_figures.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
GREY, BLUE = "#B8B8B0", "#2F6FD0"
NAMES = {"decision_tree_host": "Decision Tree", "random_forest_host": "Random Forest",
         "xgboost_host": "XGBoost", "xgboost_full": "XGBoost\n(full URL)"}


def f1_chart():
    df = pd.read_csv(os.path.join(RES, "f1_by_model.csv"))
    models = list(dict.fromkeys(df.model))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, m in enumerate(models):
        a = df[(df.model == m) & (df.test_set == "in_dataset")].f1.iloc[0] * 100
        b = df[(df.model == m) & (df.test_set == "external")].f1.iloc[0] * 100
        ax.bar(i - 0.2, a, 0.38, color=GREY, label="In-dataset test (PhiUSIIL)" if i == 0 else None)
        ax.bar(i + 0.2, b, 0.38, color=BLUE, label="Newer phishing + Tranco (3–20 Nov 2026)" if i == 0 else None)
        ax.text(i - 0.2, a + 1, f"{a:.1f}", ha="center", fontsize=9)
        ax.text(i + 0.2, b + 1, f"{b:.1f}", ha="center", fontsize=9, weight="bold")
    ax.set_xticks(range(len(models)), [NAMES[m] for m in models])
    ax.set_ylabel("F1 score (%)")
    ax.set_ylim(0, 120)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.0))
    ax.set_title("F1 by model and test set (unseen domains in every test set)", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f1_by_model.png"), dpi=160)


def shap_chart(name, title):
    df = pd.read_csv(os.path.join(RES, f"shap_importance_{name}.csv")).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [BLUE if i == len(df) - 1 else GREY for i in range(len(df))]
    ax.barh(df.plain_name, df.mean_abs_shap, color=colors)
    for y, v in enumerate(df.mean_abs_shap):
        ax.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"shap_{name}.png"), dpi=160)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    f1_chart()
    shap_chart("host", "App model (website-name features): top 10 by mean |SHAP|")
    shap_chart("full", "Full-URL model: top 10 by mean |SHAP|")
    print("figures written to", FIG)
