"""
app.py
------
ReviewGuard AI: Product Review Authenticity & Rating Integrity Analyzer
Interactive 3-Tab Streamlit Application:
  - Tab 1: Live Review Inspector (single review, presets, feature signals & explanation)
  - Tab 2: Bulk CSV Audit (batch upload or built-in sample, rating shift analysis, CSV export)
  - Tab 3: Model Evaluation & Architecture (loss/accuracy curves, confusion matrix, ROC, comparison)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from features import (
    FeaturePipeline,
    extract_behavioral_dataframe,
    extract_single_behavioral_features,
    generate_audit_sample_batch,
    standardize_review_dataframe,
)
from model import ReviewGuardANN
from train import (
    METRICS_PATH,
    MODEL_PATH,
    PIPELINE_PATH,
    predict_ann,
    run_training_pipeline,
)

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ReviewGuard AI | ANN Authenticity Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Preset Examples for Tab 1
# ---------------------------------------------------------------------------
PRESETS: Dict[str, Dict[str, Any]] = {
    "genuine": {
        "label": "Genuine Review",
        "rating": 4,
        "text": (
            "Really solid wireless earbuds for daily commuting. Battery lasts around seven "
            "hours on medium volume and Bluetooth stays stable on the train. The charging "
            "case is slightly glossy so it picks up fingerprints, but sound clarity is great."
        ),
    },
    "overhyped": {
        "label": "Over-Hyped / Paid-Style",
        "rating": 5,
        "text": (
            "BEST WIRELESS EARBUDS EVER!!!! OMG AMAZING PRODUCT!! BUY THIS RIGHT NOW!!!! "
            "100% PERFECT MIRACLE ITEM SO AWESOME SO GOOD TELL EVERYONE!!!!"
        ),
    },
    "mismatch": {
        "label": "Rating-Sentiment Mismatch",
        "rating": 5,
        "text": (
            "Terrible product, arrived defective and broke on day one. Total waste of money, "
            "flimsy plastic and completely useless. Returning immediately."
        ),
    },
}


# ---------------------------------------------------------------------------
# Artifact Loading & Caching
# ---------------------------------------------------------------------------
def ensure_artifacts_exist() -> None:
    """Auto-train on built-in sample dataset if artifacts do not exist yet."""
    if not (MODEL_PATH.exists() and PIPELINE_PATH.exists() and METRICS_PATH.exists()):
        with st.spinner("First-time setup: generating dataset and training ANN + Baseline..."):
            run_training_pipeline()


@st.cache_resource(show_spinner=False)
def load_artifacts() -> Tuple[ReviewGuardANN, FeaturePipeline, Dict[str, Any]]:
    """Load trained PyTorch ANN, fitted FeaturePipeline, and saved evaluation metrics."""
    ensure_artifacts_exist()

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = ReviewGuardANN(
        input_dim=checkpoint["input_dim"],
        hidden_dims=checkpoint["hidden_dims"],
        dropout_rates=checkpoint["dropout_rates"],
        use_batchnorm=checkpoint.get("use_batchnorm", True),
        use_dropout=checkpoint.get("use_dropout", True),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    pipeline = FeaturePipeline.load(PIPELINE_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return model, pipeline, metrics


def get_top_tfidf_tokens(pipeline: FeaturePipeline, text: str, top_k: int = 8) -> List[Tuple[str, float]]:
    """Return the highest-weighted TF-IDF terms present in the given review text."""
    vec = pipeline.tfidf.transform([text]).toarray()[0]
    terms = pipeline.tfidf.get_feature_names_out()
    nonzero_idx = np.where(vec > 0)[0]
    if len(nonzero_idx) == 0:
        return []
    sorted_idx = nonzero_idx[np.argsort(vec[nonzero_idx])[::-1]][:top_k]
    return [(str(terms[i]), round(float(vec[i]), 4)) for i in sorted_idx]


def build_signal_explanations(feats: Dict[str, float], prob_suspicious: float) -> List[str]:
    """Generate human-readable explanations of the behavioral signals detected."""
    notes: List[str] = []

    if feats["rating_sentiment_mismatch"] >= 0.85:
        notes.append(
            f"**High Rating–Sentiment Mismatch ({feats['rating_sentiment_mismatch']:.2f}):** "
            f"Star rating ({int(feats['star_rating'])}★) strongly conflicts with text sentiment "
            f"({feats['sentiment_score']:+.2f})."
        )
    else:
        notes.append(
            f"**Consistent Rating & Sentiment (Mismatch = {feats['rating_sentiment_mismatch']:.2f}):** "
            f"Star rating ({int(feats['star_rating'])}★) aligns with text tone ({feats['sentiment_score']:+.2f})."
        )

    if feats["exclamation_count"] >= 3:
        notes.append(
            f"**Excessive Exclamation Marks ({int(feats['exclamation_count'])}):** "
            "Heavy punctuation bursts are common in promotional/paid spam."
        )

    if feats["uppercase_ratio"] >= 0.25:
        notes.append(
            f"**Elevated Uppercase Ratio ({feats['uppercase_ratio']:.1%}):** "
            "ALL-CAPS emphasis indicates aggressive hype or bot templates."
        )

    if feats["word_count"] >= 15 and feats["exclamation_count"] <= 2 and feats["uppercase_ratio"] < 0.15:
        notes.append(
            f"**Balanced Detail & Formatting ({int(feats['word_count'])} words):** "
            "Natural phrasing and moderate punctuation align with genuine buyer feedback."
        )
    elif feats["word_count"] < 8:
        notes.append(
            f"**Very Short Review ({int(feats['word_count'])} words):** "
            "Brief reviews rely more heavily on TF-IDF keywords and rating alignment."
        )

    if prob_suspicious >= 0.5 and len(notes) == 1:
        notes.append("**Text Vocabulary Signal:** TF-IDF n-grams matched patterns seen in suspicious reviews.")

    return notes


# ---------------------------------------------------------------------------
# Load Model & Artifacts
# ---------------------------------------------------------------------------
model, pipeline, metrics = load_artifacts()
reg_m = metrics["models"]["regularized_ann"]
ds_info = metrics["dataset"]
arch_info = metrics["architecture"]

# ---------------------------------------------------------------------------
# Sidebar: Status, Threshold Control, & Retraining
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🛡️ ReviewGuard AI")
    st.caption("BS AI 5th-Semester ANN Project")
    st.divider()

    st.subheader("Model Snapshot")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Test Acc", f"{reg_m['accuracy']*100:.1f}%")
    col_s2.metric("ROC-AUC", f"{reg_m['roc_auc']:.3f}")
    st.caption(
        f"**Source:** {ds_info['source']}\n\n"
        f"**Features:** {ds_info['input_dim']} ({ds_info['tfidf_dim']} TF-IDF + "
        f"{ds_info['behavioral_dim']} Behavioral)\n\n"
        f"**Parameters:** {arch_info['param_count']:,}"
    )

    st.divider()
    threshold = st.slider(
        "Suspicion Decision Threshold",
        min_value=0.20,
        max_value=0.80,
        value=0.50,
        step=0.05,
        help="Probability P(Suspicious) >= threshold flags a review as Suspicious.",
    )
    st.info("**Label Legend:** `0` = Genuine | `1` = Suspicious / Fake")

    st.divider()
    st.subheader("Retrain Model")
    if st.button("Retrain on Built-In Dataset", use_container_width=True):
        with st.spinner("Retraining ANN + Logistic Regression + Ablation..."):
            run_training_pipeline()
        st.cache_resource.clear()
        st.success("Model retrained successfully!")
        st.rerun()

    train_csv = st.file_uploader(
        "Or upload labeled CSV (`review_text`, `star_rating`, `label`)",
        type=["csv"],
        key="sidebar_train_csv",
    )
    if train_csv is not None:
        if st.button("Train on Uploaded CSV", type="primary", use_container_width=True):
            try:
                raw_df = pd.read_csv(train_csv)
                _ = standardize_review_dataframe(raw_df, require_label=True)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    raw_df.to_csv(tmp.name, index=False)
                    tmp_path = tmp.name
                with st.spinner("Training ANN on your custom CSV..."):
                    run_training_pipeline(csv_path=tmp_path)
                Path(tmp_path).unlink(missing_ok=True)
                st.cache_resource.clear()
                st.success("Trained on uploaded CSV!")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not train on CSV: {exc}")

# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown("## 🛡️ ReviewGuard AI: Product Review Authenticity & Rating Integrity Analyzer")
st.caption(
    "Hybrid Multi-Layer Perceptron (TF-IDF + Behavioral Signals) with BatchNorm, Dropout, "
    "EarlyStopping, Controlled Baseline Comparison & Overfitting Ablation."
)

tab1, tab2, tab3 = st.tabs(
    [
        "🔍 Tab 1 — Live Review Inspector",
        "📊 Tab 2 — Bulk CSV Audit",
        "🧠 Tab 3 — Model Evaluation & Architecture",
    ]
)

# ===========================================================================
# TAB 1: LIVE REVIEW INSPECTOR
# ===========================================================================
with tab1:
    if "inspector_text" not in st.session_state:
        st.session_state["inspector_text"] = PRESETS["genuine"]["text"]
    if "inspector_rating" not in st.session_state:
        st.session_state["inspector_rating"] = PRESETS["genuine"]["rating"]

    def _apply_preset(preset_key: str) -> None:
        st.session_state["inspector_text"] = PRESETS[preset_key]["text"]
        st.session_state["inspector_rating"] = PRESETS[preset_key]["rating"]

    st.markdown("#### Quick Sample Presets")
    p_col1, p_col2, p_col3 = st.columns(3)
    p_col1.button(
        "✅ Genuine Review",
        use_container_width=True,
        on_click=_apply_preset,
        args=("genuine",),
    )
    p_col2.button(
        "🚨 Over-Hyped / Paid-Style",
        use_container_width=True,
        on_click=_apply_preset,
        args=("overhyped",),
    )
    p_col3.button(
        "⚠️ Rating-Sentiment Mismatch",
        use_container_width=True,
        on_click=_apply_preset,
        args=("mismatch",),
    )

    in_col1, in_col2 = st.columns([3, 1])
    with in_col1:
        review_input = st.text_area(
            "Product Review Text",
            key="inspector_text",
            height=130,
            placeholder="Paste or type a product review to inspect...",
        )
    with in_col2:
        star_input = st.select_slider(
            "Star Rating (1–5)",
            options=[1, 2, 3, 4, 5],
            key="inspector_rating",
        )
        analyze_clicked = st.button("🔎 Analyze Review", type="primary", use_container_width=True)

    # Always inspect current input cleanly (if non-empty)
    if review_input.strip():
        single_df = pd.DataFrame([{"review_text": review_input, "star_rating": float(star_input)}])
        X_single = pipeline.transform(single_df)
        prob_suspicious = float(predict_ann(model, X_single)[0])
        prob_genuine = 1.0 - prob_suspicious
        is_suspicious = prob_suspicious >= threshold
        confidence = prob_suspicious if is_suspicious else prob_genuine

        st.divider()
        res_col1, res_col2 = st.columns([1.2, 1.8])

        with res_col1:
            if is_suspicious:
                st.error(f"### 🚨 Verdict: SUSPICIOUS / FAKE\nConfidence: **{confidence*100:.1f}%**")
            else:
                st.success(f"### ✅ Verdict: GENUINE REVIEW\nConfidence: **{confidence*100:.1f}%**")

            st.write(f"**P(Suspicious):** `{prob_suspicious:.4f}`  |  **Threshold:** `{threshold:.2f}`")
            st.progress(min(max(prob_suspicious, 0.0), 1.0))

        feats = extract_single_behavioral_features(review_input, star_input)
        with res_col2:
            st.markdown("#### Why This Verdict?")
            for note in build_signal_explanations(feats, prob_suspicious):
                st.markdown(f"- {note}")

        st.markdown("#### Engineered Behavioral & Metadata Signals")
        m_cols = st.columns(7)
        m_cols[0].metric("Star Rating", f"{int(feats['star_rating'])} ★")
        m_cols[1].metric("Words", f"{int(feats['word_count'])}")
        m_cols[2].metric("Characters", f"{int(feats['char_count'])}")
        m_cols[3].metric("Exclamations (!)", f"{int(feats['exclamation_count'])}")
        m_cols[4].metric("Uppercase %", f"{feats['uppercase_ratio']*100:.1f}%")
        m_cols[5].metric("Sentiment", f"{feats['sentiment_score']:+.2f}")
        m_cols[6].metric("Mismatch", f"{feats['rating_sentiment_mismatch']:.2f}")

        top_tokens = get_top_tfidf_tokens(pipeline, review_input, top_k=8)
        if top_tokens:
            st.markdown("#### Active TF-IDF Terms Detected")
            tok_df = pd.DataFrame(top_tokens, columns=["TF-IDF Token / Bigram", "TF-IDF Weight"])
            st.dataframe(tok_df, use_container_width=True, hide_index=True)
    else:
        st.warning("Enter review text above to run inspection.")

# ===========================================================================
# TAB 2: BULK CSV AUDIT
# ===========================================================================
with tab2:
    st.markdown("#### Upload Product Reviews CSV or Audit Built-In Sample Batch")
    st.caption(
        "Required columns: `review_text` (or `text`/`review`) and `star_rating` (or `rating`/`stars`)."
    )

    b_col1, b_col2 = st.columns([2.5, 1])
    with b_col1:
        bulk_file = st.file_uploader("Upload CSV for Bulk Audit", type=["csv"], key="bulk_csv")
    with b_col2:
        st.write("")
        st.write("")
        use_sample_batch = st.button("Load Built-In Sample Batch (40)", use_container_width=True)

    if bulk_file is not None:
        try:
            raw_bulk = pd.read_csv(bulk_file)
            st.session_state["bulk_df"] = standardize_review_dataframe(raw_bulk, require_label=False)
            st.session_state["bulk_source"] = f"Uploaded file: {bulk_file.name}"
        except Exception as exc:
            st.error(f"Invalid CSV format: {exc}")
    elif use_sample_batch or "bulk_df" not in st.session_state:
        st.session_state["bulk_df"] = generate_audit_sample_batch(n_samples=40, seed=99)
        st.session_state["bulk_source"] = "Built-in Sample Audit Batch (40 reviews)"

    audit_df = st.session_state.get("bulk_df")
    if audit_df is not None and len(audit_df) > 0:
        st.caption(f"Currently auditing: **{st.session_state.get('bulk_source', '')}**")

        X_bulk = pipeline.transform(audit_df)
        bulk_probs = predict_ann(model, X_bulk)
        beh_bulk = extract_behavioral_dataframe(audit_df)

        results_df = audit_df[["review_text", "star_rating"]].copy()
        results_df["suspicion_prob"] = np.round(bulk_probs, 4)
        results_df["prediction"] = np.where(bulk_probs >= threshold, "Suspicious", "Genuine")
        results_df["sentiment_score"] = beh_bulk["sentiment_score"].values
        results_df["rating_mismatch"] = beh_bulk["rating_sentiment_mismatch"].values
        results_df["exclamations"] = beh_bulk["exclamation_count"].astype(int).values

        total_n = len(results_df)
        susp_mask = results_df["prediction"] == "Suspicious"
        susp_n = int(susp_mask.sum())
        gen_n = total_n - susp_n

        raw_avg_rating = float(results_df["star_rating"].mean())
        genuine_avg_rating = (
            float(results_df.loc[~susp_mask, "star_rating"].mean()) if gen_n > 0 else float("nan")
        )
        rating_shift = genuine_avg_rating - raw_avg_rating if gen_n > 0 else 0.0

        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
        kpi1.metric("Total Audited", f"{total_n}")
        kpi2.metric("Genuine Reviews", f"{gen_n}", f"{(gen_n/total_n)*100:.1f}%")
        kpi3.metric("Suspicious Flagged", f"{susp_n}", f"{(susp_n/total_n)*100:.1f}%", delta_color="inverse")
        kpi4.metric("Raw Avg Rating", f"{raw_avg_rating:.2f} ★")
        kpi5.metric(
            "Verified Avg Rating",
            f"{genuine_avg_rating:.2f} ★" if gen_n > 0 else "N/A",
            f"{rating_shift:+.2f} ★ shift" if gen_n > 0 else None,
        )

        # Distribution chart: Genuine vs Suspicious per Star Rating
        chart_col1, chart_col2 = st.columns([1.2, 1.8])
        with chart_col1:
            fig_dist, ax_dist = plt.subplots(figsize=(5, 3.4))
            star_levels = [1, 2, 3, 4, 5]
            gen_counts = [
                int(((results_df["star_rating"].round() == s) & (~susp_mask)).sum())
                for s in star_levels
            ]
            susp_counts = [
                int(((results_df["star_rating"].round() == s) & susp_mask).sum())
                for s in star_levels
            ]
            x_pos = np.arange(len(star_levels))
            ax_dist.bar(x_pos - 0.18, gen_counts, width=0.36, label="Genuine", color="#2e7d32")
            ax_dist.bar(x_pos + 0.18, susp_counts, width=0.36, label="Suspicious", color="#c62828")
            ax_dist.set_xticks(x_pos)
            ax_dist.set_xticklabels([f"{s}★" for s in star_levels])
            ax_dist.set_ylabel("Review Count")
            ax_dist.set_title("Authenticity Breakdown by Star Rating")
            ax_dist.legend()
            ax_dist.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig_dist)
            plt.close(fig_dist)

        with chart_col2:
            filter_choice = st.radio(
                "Filter Audited Reviews",
                options=["All", "Suspicious Only", "Genuine Only"],
                horizontal=True,
            )
            if filter_choice == "Suspicious Only":
                display_df = results_df[susp_mask]
            elif filter_choice == "Genuine Only":
                display_df = results_df[~susp_mask]
            else:
                display_df = results_df

            st.dataframe(
                display_df.sort_values(by="suspicion_prob", ascending=False),
                use_container_width=True,
                height=310,
                hide_index=True,
            )

        csv_bytes = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Export Audited Results as CSV",
            data=csv_bytes,
            file_name="reviewguard_audit_results.csv",
            mime="text/csv",
            type="primary",
        )

# ===========================================================================
# TAB 3: MODEL EVALUATION & ARCHITECTURE
# ===========================================================================
with tab3:
    st.markdown("#### 1. Controlled Comparison: Baseline vs. Unregularized Ablation vs. Regularized ANN")
    base_m = metrics["models"]["logistic_regression"]
    unreg_m = metrics["models"]["unregularized_ann"]
    reg_h = metrics["history"]["regularized_ann"]
    unreg_h = metrics["history"]["unregularized_ann"]

    comp_rows = [
        {
            "Model": "Logistic Regression (Baseline)",
            "Accuracy": base_m["accuracy"],
            "Precision": base_m["precision"],
            "Recall": base_m["recall"],
            "F1-Score": base_m["f1_score"],
            "ROC-AUC": base_m["roc_auc"],
            "Final Val Loss": "N/A",
            "Train–Val Acc Gap": "N/A",
        },
        {
            "Model": "Unregularized ANN (No BN/Dropout/ES)",
            "Accuracy": unreg_m["accuracy"],
            "Precision": unreg_m["precision"],
            "Recall": unreg_m["recall"],
            "F1-Score": unreg_m["f1_score"],
            "ROC-AUC": unreg_m["roc_auc"],
            "Final Val Loss": f"{unreg_m['final_val_loss']:.4f}",
            "Train–Val Acc Gap": f"{unreg_m['train_val_acc_gap']*100:+.2f}%",
        },
        {
            "Model": "Regularized ANN (BatchNorm + Dropout + EarlyStopping)",
            "Accuracy": reg_m["accuracy"],
            "Precision": reg_m["precision"],
            "Recall": reg_m["recall"],
            "F1-Score": reg_m["f1_score"],
            "ROC-AUC": reg_m["roc_auc"],
            "Final Val Loss": f"{reg_m['final_val_loss']:.4f}",
            "Train–Val Acc Gap": f"{reg_m['train_val_acc_gap']*100:+.2f}%",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
    st.caption(
        f"EarlyStopping stopped Regularized ANN at epoch **{reg_h['stopped_epoch']}** and restored "
        f"best weights from epoch **{reg_h['best_epoch']}** (Best Val Loss = `{reg_h['best_val_loss']:.5f}`), "
        f"compared to Unregularized ANN final Val Loss = `{unreg_m['final_val_loss']:.5f}`."
    )

    st.divider()
    st.markdown("#### 2. Training Curves & Overfitting Prevention Proof")
    curve_col1, curve_col2 = st.columns(2)

    with curve_col1:
        fig_loss, ax_loss = plt.subplots(figsize=(6, 4))
        reg_epochs = range(1, len(reg_h["train_loss"]) + 1)
        unreg_epochs = range(1, len(unreg_h["val_loss"]) + 1)

        ax_loss.plot(reg_epochs, reg_h["train_loss"], label="Reg ANN — Train Loss", color="#1565c0", linewidth=2)
        ax_loss.plot(reg_epochs, reg_h["val_loss"], label="Reg ANN — Val Loss", color="#2e7d32", linewidth=2)
        ax_loss.plot(
            unreg_epochs,
            unreg_h["val_loss"],
            label="Unregularized ANN — Val Loss (Ablation)",
            color="#c62828",
            linestyle="--",
            linewidth=1.8,
        )
        ax_loss.axvline(
            reg_h["best_epoch"],
            color="#2e7d32",
            linestyle=":",
            alpha=0.8,
            label=f"EarlyStopping Best (Epoch {reg_h['best_epoch']})",
        )
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Binary Cross-Entropy Loss")
        ax_loss.set_title("Training vs. Validation Loss (Ablation Proof)")
        ax_loss.legend(fontsize=8.5)
        ax_loss.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig_loss)
        plt.close(fig_loss)

    with curve_col2:
        fig_acc, ax_acc = plt.subplots(figsize=(6, 4))
        ax_acc.plot(reg_epochs, reg_h["train_acc"], label="Reg ANN — Train Acc", color="#1565c0", linewidth=2)
        ax_acc.plot(reg_epochs, reg_h["val_acc"], label="Reg ANN — Val Acc", color="#2e7d32", linewidth=2)
        ax_acc.plot(
            unreg_epochs,
            unreg_h["val_acc"],
            label="Unregularized ANN — Val Acc",
            color="#c62828",
            linestyle="--",
            linewidth=1.8,
        )
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_ylim(0.5, 1.02)
        ax_acc.set_title("Training vs. Validation Accuracy")
        ax_acc.legend(fontsize=8.5)
        ax_acc.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig_acc)
        plt.close(fig_acc)

    st.divider()
    st.markdown("#### 3. Held-Out Test Set Confusion Matrix & ROC Curve")
    eval_col1, eval_col2 = st.columns(2)

    with eval_col1:
        cm = np.array(reg_m["confusion_matrix"])
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        im = ax_cm.imshow(cm, cmap="Blues")
        plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        labels = ["Genuine (0)", "Suspicious (1)"]
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(labels)
        ax_cm.set_yticklabels(labels)
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("True Label")
        ax_cm.set_title("Regularized ANN Confusion Matrix (Test Set)")

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax_cm.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black",
                )
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with eval_col2:
        fig_roc, ax_roc = plt.subplots(figsize=(5.5, 4))
        ax_roc.plot(
            reg_m["roc_fpr"],
            reg_m["roc_tpr"],
            label=f"Regularized ANN (AUC = {reg_m['roc_auc']:.4f})",
            color="#1565c0",
            linewidth=2.2,
        )
        ax_roc.plot(
            base_m["roc_fpr"],
            base_m["roc_tpr"],
            label=f"Logistic Regression (AUC = {base_m['roc_auc']:.4f})",
            color="#ef6c00",
            linestyle="--",
            linewidth=1.8,
        )
        ax_roc.plot([0, 1], [0, 1], color="gray", linestyle=":", label="Random Chance (AUC = 0.50)")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("ROC Curve Comparison (Test Set)")
        ax_roc.legend(loc="lower right", fontsize=8.5)
        ax_roc.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig_roc)
        plt.close(fig_roc)

    st.divider()
    st.markdown("#### 4. Inside the ANN Architecture (How It Works)")
    arch_table = pd.DataFrame(
        [
            {
                "Stage": "Input Feature Vector",
                "Shape": f"(Batch, {ds_info['input_dim']})",
                "Components": f"{ds_info['tfidf_dim']} TF-IDF (unigrams/bigrams) + {ds_info['behavioral_dim']} Scaled Behavioral Signals",
                "Role": "Combines text semantics with rating/style integrity cues",
            },
            {
                "Stage": "Hidden Layer 1",
                "Shape": f"(Batch, {arch_info['hidden_dims'][0]})",
                "Components": f"Linear -> BatchNorm1d -> ReLU -> Dropout({arch_info['dropout_rates'][0]})",
                "Role": "Learns non-linear interactions (e.g., 5★ + negative words + '!!!')",
            },
            {
                "Stage": "Hidden Layer 2",
                "Shape": f"(Batch, {arch_info['hidden_dims'][1]})",
                "Components": f"Linear -> BatchNorm1d -> ReLU -> Dropout({arch_info['dropout_rates'][1]})",
                "Role": "Compresses higher-order authenticity patterns while preventing co-adaptation",
            },
            {
                "Stage": "Output Layer",
                "Shape": "(Batch, 1)",
                "Components": "Linear -> Sigmoid",
                "Role": "Outputs calibrated probability P(Suspicious) in (0, 1) for BCE Loss",
            },
        ]
    )
    st.dataframe(arch_table, use_container_width=True, hide_index=True)

    with st.expander("Step-by-Step Mathematical Walkthrough (Viva Reference)"):
        st.markdown(
            """
            1. **Leakage-Free Preprocessing:** We split raw data into Train (70%), Validation (15%), and Test (15%) first.
               `TfidfVectorizer` and `StandardScaler` are fitted **only on Train**, then applied to Validation and Test.
            2. **Forward Pass:** Input vector $x$ passes through affine transforms $z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}$,
               normalized via BatchNorm, activated by $\\text{ReLU}(z) = \\max(0, z)$, and regularized with Dropout during training.
            3. **Prediction & Loss:** Final layer computes $\\hat{y} = \\sigma(z^{(L)}) = \\frac{1}{1 + e^{-z^{(L)}}}$ and measures error using
               **Binary Cross-Entropy**: $\\mathcal{L} = -[y \\log(\\hat{y}) + (1 - y)\\log(1 - \\hat{y})]$.
            4. **Backpropagation & Optimization:** `loss.backward()` applies the chain rule to compute $\\frac{\\partial \\mathcal{L}}{\\partial W^{(l)}}$,
               and **Adam** updates weights using adaptive first/second gradient moments + L2 weight decay (`1e-4`).
            5. **EarlyStopping:** Validation loss is monitored each epoch; if it stops improving for 8 consecutive epochs, training halts
               and restores the lowest-validation-loss checkpoint.
            """
        )
