"""Portuguese Review Root-Cause NLP Engine (TF-IDF + NMF + Business Taxonomy & Revenue-at-Risk)."""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Built-in Portuguese stopwords (accent-stripped) so zero external NLTK download is required
PT_STOPWORDS: set[str] = {
    "a", "ao", "aos", "as", "ate", "com", "como", "da", "das", "de", "dela", "dele",
    "deles", "demais", "depois", "do", "dos", "e", "ela", "elas", "ele", "eles", "em",
    "entre", "era", "essa", "esse", "esta", "estao", "este", "eu", "foi", "fomos",
    "foram", "ha", "isso", "isto", "ja", "la", "lhe", "lhes", "lo", "mas", "me",
    "mesmo", "meu", "meus", "minha", "minhas", "muito", "na", "nas", "nem", "no",
    "nos", "nossa", "nosso", "num", "numa", "o", "os", "ou", "para", "pela", "pelas",
    "pelo", "pelos", "por", "porque", "pra", "pro", "qual", "quando", "que", "quem",
    "se", "sem", "seu", "seus", "so", "somente", "sua", "suas", "tambem", "te",
    "tem", "tenho", "ter", "teve", "tinha", "toda", "todas", "todo", "todos", "tu",
    "tua", "tudo", "um", "uma", "umas", "uns", "vai", "voce", "voces", "vos",
}

ROOT_CAUSE_CATEGORIES: list[str] = [
    "Late Delivery / Logistics Delay",
    "Wrong or Missing Item",
    "Damaged or Defective Product",
    "Product Quality / Expectation Mismatch",
    "Poor Communication / Order Cancellation",
    "Positive Praise / Satisfied",
]

# Accent-normalized Portuguese root-cause keyword lexicons for topic naming & short-text boosting
CATEGORY_LEXICON: dict[str, list[str]] = {
    "Late Delivery / Logistics Delay": [
        "atraso", "atrasado", "atrasada", "atrasou", "demora", "demorou", "fora prazo",
        "correios", "entrega atrasada", "nao entregue", "ainda nao", "dias uteis",
        "aguardando", "extravio", "entregue fora", "passou prazo", "nao recebi",
        "nao chegou", "nunca chegou", "previsao", "atrasando",
    ],
    "Wrong or Missing Item": [
        "faltou", "faltando", "incompleto", "errado", "errada", "trocado", "outro produto",
        "veio apenas", "veio so", "somente um", "duas unidades", "comprei dois",
        "comprei duas", "nao veio", "veio outro", "modelo errado", "cor errada",
        "tamanho errado", "divergente", "diferente anunciado", "pedi", "veio faltando",
    ],
    "Damaged or Defective Product": [
        "quebrado", "quebrada", "defeito", "defeituoso", "defeituosa", "danificado",
        "danificada", "estragado", "amassado", "amassada", "rasgado", "arranhado",
        "nao funciona", "parou de", "estourado", "vazando", "trincado", "avaria",
        "nao liga", "queimado", "rachado",
    ],
    "Product Quality / Expectation Mismatch": [
        "qualidade", "pessima", "pessimo", "horrivel", "fraco", "fragil", "falso",
        "falsificado", "diferente", "foto", "propaganda", "enganosa", "ruim",
        "nao gostei", "decepcionado", "decepcionante", "barato", "material", "baixa qualidade",
    ],
    "Poor Communication / Order Cancellation": [
        "cancelado", "cancelaram", "estorno", "reembolso", "dinheiro", "contato",
        "resposta", "atendimento", "vendedor", "nao responde", "nota fiscal",
        "sac", "devolucao", "devolver", "sem retorno", "cancelamento",
    ],
    "Positive Praise / Satisfied": [
        "otimo", "otima", "excelente", "bom", "boa", "recomendo", "rapido", "rapida",
        "antes prazo", "antes do prazo", "parabens", "adorei", "amei", "perfeito",
        "perfeita", "satisfeito", "satisfeita", "maravilhoso", "superou", "certinho",
        "lindo", "ok", "certo", "dentro prazo",
    ],
}


def normalize_portuguese_text(text: str | None) -> str:
    """Lowercase, strip accents, URLs, digits, and punctuation for Portuguese NLP."""
    if not text or not isinstance(text, str):
        return ""
    s = text.lower().strip()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z\s]", " ", s)
    tokens = [tok for tok in s.split() if len(tok) >= 2 and tok not in PT_STOPWORDS]
    return " ".join(tokens)


def map_topic_to_business_category(top_terms: list[str]) -> str:
    """Map an NMF topic's top terms to the best-matching English business category."""
    best_cat = "Product Quality / Expectation Mismatch"
    best_score = -1.0
    term_set = set(top_terms)
    for cat, keywords in CATEGORY_LEXICON.items():
        score = 0.0
        for rank, term in enumerate(top_terms):
            weight = 1.0 / (1.0 + 0.15 * rank)
            for kw in keywords:
                if kw == term:
                    score += weight * (1.5 if " " in kw else 1.0)
                elif len(kw) >= 5 and (kw in term or term in kw) and " " not in kw:
                    score += 0.6 * weight
        score += 0.2 * len(term_set & set(keywords))
        if score > best_score:
            best_score = score
            best_cat = cat
    return best_cat


def analyze_review_text(
    text: str,
    bundle: dict[str, Any],
    review_score: int | None = None,
) -> dict[str, Any]:
    """Classify a Portuguese review string into an English root cause with confidence & keywords."""
    cleaned = normalize_portuguese_text(text)
    if not cleaned:
        fallback_cat = (
            "Positive Praise / Satisfied"
            if (review_score is not None and review_score >= 4)
            else "Product Quality / Expectation Mismatch"
        )
        return {
            "cleaned_text": "",
            "root_cause": fallback_cat,
            "confidence": 0.5,
            "matched_keywords": [],
            "severity": "positive" if fallback_cat.startswith("Positive") else "medium",
        }

    vectorizer: TfidfVectorizer = bundle["vectorizer"]
    nmf: NMF = bundle["nmf"]
    topic_to_category: dict[int, str] = bundle["topic_to_category"]

    tfidf_vec = vectorizer.transform([cleaned])
    topic_weights = nmf.transform(tfidf_vec)[0]

    # Combine NMF topic projection with transparent lexicon scores for crisp short-text handling
    cat_scores: dict[str, float] = {cat: 0.0 for cat in ROOT_CAUSE_CATEGORIES}
    topic_sum = float(np.sum(topic_weights))
    if topic_sum > 1e-8:
        norm_topics = topic_weights / topic_sum
        for tidx, w in enumerate(norm_topics):
            cat = topic_to_category[int(tidx)]
            cat_scores[cat] += float(w)

    matched_by_cat: dict[str, list[str]] = {cat: [] for cat in ROOT_CAUSE_CATEGORIES}
    padded = f" {cleaned} "
    for cat, keywords in CATEGORY_LEXICON.items():
        for kw in keywords:
            if f" {kw} " in padded or (len(kw) >= 5 and kw in cleaned):
                matched_by_cat[cat].append(kw)
                cat_scores[cat] += 0.35

    # Respect review_score polarity if explicitly provided (e.g., 1-2 star never positive praise)
    if review_score is not None and review_score <= 2:
        cat_scores["Positive Praise / Satisfied"] *= 0.05
    elif review_score is not None and review_score >= 4 and not any(
        matched_by_cat[c] for c in ROOT_CAUSE_CATEGORIES if not c.startswith("Positive")
    ):
        cat_scores["Positive Praise / Satisfied"] += 0.35

    best_cat = max(cat_scores, key=lambda k: cat_scores[k])
    total_score = sum(cat_scores.values())
    confidence = round(float(cat_scores[best_cat] / max(total_score, 1e-6)), 3)
    matched_kws = matched_by_cat[best_cat][:6]
    if not matched_kws:
        # Surface top TF-IDF terms present in this text
        feat_names = vectorizer.get_feature_names_out()
        row_arr = tfidf_vec.toarray()[0]
        nz = np.argsort(-row_arr)[:4]
        matched_kws = [str(feat_names[i]) for i in nz if row_arr[i] > 0]

    if best_cat.startswith("Positive"):
        severity = "positive"
    elif best_cat in {"Late Delivery / Logistics Delay", "Damaged or Defective Product", "Wrong or Missing Item"}:
        severity = "high"
    else:
        severity = "medium"

    return {
        "cleaned_text": cleaned,
        "root_cause": best_cat,
        "confidence": confidence,
        "matched_keywords": matched_kws,
        "severity": severity,
    }


def run_nlp_root_cause(config_path: str | Path | None = None) -> dict[str, Any]:
    """Train TF-IDF + NMF Portuguese root-cause engine and quantify Revenue-at-Risk (BRL)."""
    cfg = load_config(config_path)
    warehouse_db = resolve_path(cfg["paths"]["warehouse_db"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(warehouse_db), read_only=True)
    try:
        rev_df = con.execute(
            """
            SELECT
                dr.review_id,
                dr.order_id,
                dr.review_score,
                dr.review_comment_title,
                dr.review_comment_message,
                fo.primary_category_en,
                fo.customer_state,
                fo.primary_seller_id,
                fo.purchase_ts,
                GREATEST(fo.total_payment_value, fo.total_price + fo.total_freight, 0.0) AS order_revenue_brl
            FROM dim_reviews dr
            INNER JOIN fact_orders fo ON dr.order_id = fo.order_id;
            """
        ).fetchdf()
    finally:
        con.close()

    # Combine title & message cleanly
    raw_msg = (
        rev_df["review_comment_title"].fillna("")
        + " "
        + rev_df["review_comment_message"].fillna("")
    ).str.strip()
    rev_df["full_comment"] = raw_msg
    rev_df["cleaned_text"] = rev_df["full_comment"].map(normalize_portuguese_text)
    rev_df["has_comment"] = rev_df["cleaned_text"].str.len() > 0

    text_df = rev_df[rev_df["has_comment"]].copy()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=int(cfg["nlp"]["max_features"]),
        min_df=int(cfg["nlp"]["min_df"]),
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(text_df["cleaned_text"])

    n_topics = int(cfg["nlp"]["n_topics"])
    nmf = NMF(
        n_components=n_topics,
        random_state=int(cfg["nlp"]["random_seed"]),
        init="nndsvda",
        max_iter=400,
    )
    W = nmf.fit_transform(tfidf_matrix)
    feat_names = vectorizer.get_feature_names_out()

    topic_descriptions: list[dict[str, Any]] = []
    topic_to_category: dict[int, str] = {}
    for tidx in range(n_topics):
        top_idx = np.argsort(-nmf.components_[tidx])[:12]
        top_terms = [str(feat_names[i]) for i in top_idx]
        mapped_cat = map_topic_to_business_category(top_terms)
        topic_to_category[tidx] = mapped_cat
        topic_descriptions.append(
            {
                "topic_id": tidx,
                "mapped_category": mapped_cat,
                "top_terms": top_terms[:8],
            }
        )

    bundle = {
        "vectorizer": vectorizer,
        "nmf": nmf,
        "topic_to_category": topic_to_category,
        "topic_descriptions": topic_descriptions,
    }
    joblib.dump(bundle, models_dir / "nlp_root_cause_bundle.joblib", compress=3)

    # Vectorized batch classification for all commented reviews
    # Normalized NMF topic scores mapped to categories
    row_sums = np.maximum(W.sum(axis=1, keepdims=True), 1e-8)
    W_norm = W / row_sums
    cat_idx_map = {cat: i for i, cat in enumerate(ROOT_CAUSE_CATEGORIES)}
    cat_score_mat = np.zeros((len(text_df), len(ROOT_CAUSE_CATEGORIES)), dtype=np.float64)
    for tidx in range(n_topics):
        cidx = cat_idx_map[topic_to_category[tidx]]
        cat_score_mat[:, cidx] += W_norm[:, tidx]

    # Transparent lexicon signals
    cleaned_series = text_df["cleaned_text"].tolist()
    scores_series = text_df["review_score"].to_numpy()
    for r_i, txt in enumerate(cleaned_series):
        padded = f" {txt} "
        neg_hits = False
        for cat, keywords in CATEGORY_LEXICON.items():
            cidx = cat_idx_map[cat]
            for kw in keywords:
                if f" {kw} " in padded or (len(kw) >= 5 and kw in txt):
                    cat_score_mat[r_i, cidx] += 0.35
                    if not cat.startswith("Positive"):
                        neg_hits = True
        if scores_series[r_i] <= 2:
            cat_score_mat[r_i, cat_idx_map["Positive Praise / Satisfied"]] *= 0.05
        elif scores_series[r_i] >= 4 and not neg_hits:
            cat_score_mat[r_i, cat_idx_map["Positive Praise / Satisfied"]] += 0.35

    best_idx = np.argmax(cat_score_mat, axis=1)
    best_scores = cat_score_mat[np.arange(len(text_df)), best_idx]
    total_scores = np.maximum(cat_score_mat.sum(axis=1), 1e-6)

    text_df["root_cause"] = [ROOT_CAUSE_CATEGORIES[i] for i in best_idx]
    text_df["confidence"] = np.round(best_scores / total_scores, 3)
    text_df["is_bad_review"] = (text_df["review_score"] <= 2).astype(int)

    text_df.to_parquet(processed_dir / "nlp_reviews_classified.parquet", index=False)

    # Quantify Revenue-at-Risk (1-2 star orders)
    bad_all = rev_df[rev_df["review_score"] <= 2]
    bad_text = text_df[text_df["review_score"] <= 2].copy()

    total_bad_reviews_all = int(len(bad_all))
    total_rev_at_risk_all = float(bad_all["order_revenue_brl"].sum())
    total_bad_reviews_text = int(len(bad_text))
    total_rev_at_risk_text = float(bad_text["order_revenue_brl"].sum())

    rc_summary = (
        bad_text.groupby("root_cause")
        .agg(
            bad_reviews=("order_id", "count"),
            revenue_at_risk_brl=("order_revenue_brl", "sum"),
            avg_order_value_brl=("order_revenue_brl", "mean"),
            avg_rating=("review_score", "mean"),
        )
        .reset_index()
        .sort_values("revenue_at_risk_brl", ascending=False)
    )
    rc_summary["bad_review_share_pct"] = 100.0 * rc_summary["bad_reviews"] / max(total_bad_reviews_text, 1)
    rc_summary["revenue_at_risk_share_pct"] = (
        100.0 * rc_summary["revenue_at_risk_brl"] / max(total_rev_at_risk_text, 1.0)
    )

    by_category = (
        bad_text.groupby(["primary_category_en", "root_cause"])
        .agg(bad_reviews=("order_id", "count"), revenue_at_risk_brl=("order_revenue_brl", "sum"))
        .reset_index()
        .sort_values("revenue_at_risk_brl", ascending=False)
    )
    by_state = (
        bad_text.groupby(["customer_state", "root_cause"])
        .agg(bad_reviews=("order_id", "count"), revenue_at_risk_brl=("order_revenue_brl", "sum"))
        .reset_index()
        .sort_values("revenue_at_risk_brl", ascending=False)
    )

    min_seller_orders = int(cfg["nlp"]["min_seller_orders_for_ranking"])
    seller_all = (
        rev_df.groupby("primary_seller_id")
        .agg(
            total_orders=("order_id", "count"),
            bad_orders=("review_score", lambda s: int((s <= 2).sum())),
            total_revenue_brl=("order_revenue_brl", "sum"),
            rev_at_risk_brl=("order_revenue_brl", lambda s: float(s[rev_df.loc[s.index, "review_score"] <= 2].sum())),
        )
        .reset_index()
    )
    seller_all = seller_all[seller_all["total_orders"] >= min_seller_orders].copy()
    seller_all["bad_review_rate_pct"] = 100.0 * seller_all["bad_orders"] / seller_all["total_orders"]
    # Dominant root cause per seller
    seller_dom = (
        bad_text.groupby(["primary_seller_id", "root_cause"])["order_id"]
        .count()
        .reset_index(name="cnt")
        .sort_values("cnt", ascending=False)
        .drop_duplicates("primary_seller_id")
        .rename(columns={"root_cause": "top_root_cause"})[["primary_seller_id", "top_root_cause"]]
    )
    worst_sellers = (
        seller_all.merge(seller_dom, on="primary_seller_id", how="left")
        .sort_values("rev_at_risk_brl", ascending=False)
        .head(20)
    )

    by_category.to_parquet(processed_dir / "nlp_by_category.parquet", index=False)
    by_state.to_parquet(processed_dir / "nlp_by_state.parquet", index=False)
    worst_sellers.to_parquet(processed_dir / "nlp_worst_sellers.parquet", index=False)

    top_states_overall = (
        bad_text.groupby("customer_state")
        .agg(bad_reviews=("order_id", "count"), revenue_at_risk_brl=("order_revenue_brl", "sum"))
        .reset_index()
        .sort_values("revenue_at_risk_brl", ascending=False)
        .head(10)
    )
    top_cats_overall = (
        bad_text.groupby("primary_category_en")
        .agg(bad_reviews=("order_id", "count"), revenue_at_risk_brl=("order_revenue_brl", "sum"))
        .reset_index()
        .sort_values("revenue_at_risk_brl", ascending=False)
        .head(10)
    )

    nlp_metrics: dict[str, Any] = {
        "total_reviewed_orders": int(len(rev_df)),
        "reviews_with_text": int(len(text_df)),
        "text_coverage_pct": round(100.0 * len(text_df) / max(len(rev_df), 1), 2),
        "total_bad_reviews_all": total_bad_reviews_all,
        "total_revenue_at_risk_all_brl": round(total_rev_at_risk_all, 2),
        "bad_reviews_with_text": total_bad_reviews_text,
        "revenue_at_risk_with_text_brl": round(total_rev_at_risk_text, 2),
        "nmf_topics": topic_descriptions,
        "root_cause_breakdown": [
            {
                "root_cause": str(r["root_cause"]),
                "bad_reviews": int(r["bad_reviews"]),
                "bad_review_share_pct": round(float(r["bad_review_share_pct"]), 2),
                "revenue_at_risk_brl": round(float(r["revenue_at_risk_brl"]), 2),
                "revenue_at_risk_share_pct": round(float(r["revenue_at_risk_share_pct"]), 2),
                "avg_order_value_brl": round(float(r["avg_order_value_brl"]), 2),
            }
            for _, r in rc_summary.iterrows()
        ],
        "top_5_states_at_risk": [
            {
                "state": str(r["customer_state"]),
                "bad_reviews": int(r["bad_reviews"]),
                "revenue_at_risk_brl": round(float(r["revenue_at_risk_brl"]), 2),
            }
            for _, r in top_states_overall.head(5).iterrows()
        ],
        "top_5_categories_at_risk": [
            {
                "category": str(r["primary_category_en"]),
                "bad_reviews": int(r["bad_reviews"]),
                "revenue_at_risk_brl": round(float(r["revenue_at_risk_brl"]), 2),
            }
            for _, r in top_cats_overall.head(5).iterrows()
        ],
        "top_5_worst_sellers": [
            {
                "seller_id": str(r["primary_seller_id"]),
                "total_orders": int(r["total_orders"]),
                "bad_orders": int(r["bad_orders"]),
                "bad_review_rate_pct": round(float(r["bad_review_rate_pct"]), 2),
                "revenue_at_risk_brl": round(float(r["rev_at_risk_brl"]), 2),
                "top_root_cause": str(r["top_root_cause"] or "Mixed"),
            }
            for _, r in worst_sellers.head(5).iterrows()
        ],
    }

    update_metrics_summary("nlp", nlp_metrics, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "NLP Root-Cause complete | Commented reviews=%d | 1-2 star Rev-at-Risk (all)=R$%.2f",
        len(text_df),
        total_rev_at_risk_all,
    )
    return nlp_metrics


if __name__ == "__main__":
    run_nlp_root_cause()
