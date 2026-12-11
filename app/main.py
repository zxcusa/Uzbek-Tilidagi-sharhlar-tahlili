"""FastAPI backend for GuestPulse Uzbek review sentiment analysis and business dashboard."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.preprocessing import extract_business_aspects, normalize_uzbek_text  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data" / "uzbek_reviews.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_pipeline.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="GuestPulse API",
    description="O'zbek tilidagi do'kon va restoran sharhlarini sentiment tahlil qilish va biznes dashboard API",
    version="1.1.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=2000, description="O'zbek tilidagi sharh matni")


def _load_model() -> Any:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Run src/ml/train.py first.")
    return joblib.load(MODEL_PATH)


def _load_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _load_reviews() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise RuntimeError(f"Dataset not found at {DATA_PATH}. Run src/data/generate_dataset.py first.")
    df = pd.read_csv(DATA_PATH)
    df["month"] = df["date"].astype(str).str.slice(0, 7)
    df["aspects"] = df["review_text"].astype(str).apply(extract_business_aspects)
    return df


MODEL = _load_model()


def predict_single(text: str) -> dict[str, Any]:
    """Predict sentiment probabilities and extract business aspects for one Uzbek review."""
    cleaned = (text or "").strip()
    normalized = normalize_uzbek_text(cleaned)
    if not cleaned or not normalized:
        raise HTTPException(
            status_code=400,
            detail="Sharh matnida tahlil qilish uchun kamida bitta ma'noli so'z bo'lishi kerak.",
        )

    probs_arr = MODEL.predict_proba([cleaned])[0]
    classes = list(MODEL.classes_)
    probs = {cls: round(float(p), 4) for cls, p in zip(classes, probs_arr)}
    predicted = max(probs, key=probs.get)
    confidence = probs[predicted]

    return {
        "text": cleaned,
        "normalized_text": normalized,
        "sentiment": predicted,
        "confidence": round(confidence, 4),
        "probabilities": {
            "positive": probs.get("positive", 0.0),
            "neutral": probs.get("neutral", 0.0),
            "negative": probs.get("negative", 0.0),
        },
        "aspects": extract_business_aspects(cleaned),
    }


def _read_uploaded_csv(content: bytes) -> pd.DataFrame:
    """Read uploaded CSV bytes with encoding and delimiter fallbacks."""
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1251", "latin1"):
        try:
            return pd.read_csv(io.BytesIO(content), encoding=enc, sep=None, engine="python")
        except Exception as exc:
            last_err = exc
    raise HTTPException(status_code=400, detail=f"CSV faylni o'qishda xatolik: {last_err}")


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "GuestPulse"}


@app.get("/api/dashboard")
def get_dashboard_data(
    category: str = Query(default="all", description="Filter by category: all, Restoran, Do'kon"),
    sentiment: str = Query(default="all", description="Filter reviews by sentiment"),
    search: str = Query(default="", description="Search text in reviews or business name"),
) -> dict[str, Any]:
    df = _load_reviews()
    metrics = _load_metrics()

    if category != "all":
        filtered_df = df[df["category"] == category].copy()
    else:
        filtered_df = df.copy()

    total = int(len(filtered_df))
    sent_counts = filtered_df["sentiment"].value_counts().to_dict()
    pos_count = int(sent_counts.get("positive", 0))
    neu_count = int(sent_counts.get("neutral", 0))
    neg_count = int(sent_counts.get("negative", 0))
    avg_rating = round(float(filtered_df["rating"].mean()), 2) if total > 0 else 0.0

    monthly_grouped = (
        filtered_df.groupby(["month", "sentiment"]).size().unstack(fill_value=0).sort_index()
    )
    monthly_trend = [
        {
            "month": str(month),
            "positive": int(row.get("positive", 0)),
            "neutral": int(row.get("neutral", 0)),
            "negative": int(row.get("negative", 0)),
        }
        for month, row in monthly_grouped.iterrows()
    ]

    cat_breakdown = []
    for cat_name, grp in df.groupby("category"):
        c_counts = grp["sentiment"].value_counts().to_dict()
        cat_breakdown.append(
            {
                "category": str(cat_name),
                "total": int(len(grp)),
                "positive": int(c_counts.get("positive", 0)),
                "neutral": int(c_counts.get("neutral", 0)),
                "negative": int(c_counts.get("negative", 0)),
                "avg_rating": round(float(grp["rating"].mean()), 2),
            }
        )

    biz_rows = []
    for (biz_name, biz_cat), grp in filtered_df.groupby(["business_name", "category"]):
        b_total = int(len(grp))
        b_pos = int((grp["sentiment"] == "positive").sum())
        b_neg = int((grp["sentiment"] == "negative").sum())
        biz_rows.append(
            {
                "business_name": str(biz_name),
                "category": str(biz_cat),
                "total": b_total,
                "positive_pct": round((b_pos / b_total) * 100, 1) if b_total else 0.0,
                "negative_pct": round((b_neg / b_total) * 100, 1) if b_total else 0.0,
                "avg_rating": round(float(grp["rating"].mean()), 2),
            }
        )
    biz_rows.sort(key=lambda x: (x["positive_pct"], x["avg_rating"]), reverse=True)

    aspect_stats: dict[str, dict[str, int]] = {}
    for _, row in filtered_df.iterrows():
        s = str(row["sentiment"])
        for asp in row["aspects"]:
            if asp not in aspect_stats:
                aspect_stats[asp] = {"positive": 0, "neutral": 0, "negative": 0}
            aspect_stats[asp][s] = aspect_stats[asp].get(s, 0) + 1

    aspect_insights = [
        {
            "aspect": asp,
            "positive": counts["positive"],
            "neutral": counts["neutral"],
            "negative": counts["negative"],
            "total": counts["positive"] + counts["neutral"] + counts["negative"],
        }
        for asp, counts in aspect_stats.items()
    ]
    aspect_insights.sort(key=lambda x: x["total"], reverse=True)

    rev_df = filtered_df
    if sentiment != "all":
        rev_df = rev_df[rev_df["sentiment"] == sentiment]
    if search.strip():
        q = search.strip().lower()
        mask = (
            rev_df["review_text"].astype(str).str.lower().str.contains(q, regex=False)
            | rev_df["business_name"].astype(str).str.lower().str.contains(q, regex=False)
        )
        rev_df = rev_df[mask]

    reviews_total_filtered = int(len(rev_df))
    rev_df = rev_df.sort_values("date", ascending=False).head(80)
    reviews_list = [
        {
            "id": int(r["id"]),
            "date": str(r["date"]),
            "business_name": str(r["business_name"]),
            "category": str(r["category"]),
            "subcategory": str(r["subcategory"]),
            "rating": int(r["rating"]),
            "review_text": str(r["review_text"]),
            "sentiment": str(r["sentiment"]),
            "aspects": list(r["aspects"]),
        }
        for _, r in rev_df.iterrows()
    ]

    return {
        "kpis": {
            "total_reviews": total,
            "positive_pct": round((pos_count / total) * 100, 1) if total else 0.0,
            "neutral_pct": round((neu_count / total) * 100, 1) if total else 0.0,
            "negative_pct": round((neg_count / total) * 100, 1) if total else 0.0,
            "avg_rating": avg_rating,
            "best_model": metrics.get("best_model", "Logistic Regression"),
            "model_accuracy": metrics.get("accuracy", 0.0),
            "model_macro_f1": metrics.get("macro_f1", 0.0),
        },
        "sentiment_distribution": {
            "positive": pos_count,
            "neutral": neu_count,
            "negative": neg_count,
        },
        "monthly_trend": monthly_trend,
        "category_breakdown": cat_breakdown,
        "business_leaderboard": biz_rows,
        "aspect_insights": aspect_insights,
        "model_metrics": metrics,
        "reviews_total_filtered": reviews_total_filtered,
        "reviews": reviews_list,
    }


@app.post("/api/predict")
def predict_review(payload: PredictRequest) -> dict[str, Any]:
    return predict_single(payload.text)


@app.post("/api/analyze-batch")
async def analyze_batch(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Faqat .csv formatidagi fayl yuklang.")

    content = await file.read()
    df = _read_uploaded_csv(content)
    if df.empty:
        raise HTTPException(status_code=400, detail="Yuklangan CSV fayl bo'sh.")

    text_col = None
    for candidate in ("review_text", "sharh", "text", "comment", "review"):
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        text_col = df.columns[0]

    texts = [t for t in df[text_col].dropna().astype(str).head(300).tolist() if normalize_uzbek_text(t)]
    if not texts:
        raise HTTPException(status_code=400, detail="CSV faylda tahlil qilish uchun ma'noli matn topilmadi.")

    results = [predict_single(t) for t in texts]
    summary = {
        "total": len(results),
        "positive": sum(1 for r in results if r["sentiment"] == "positive"),
        "neutral": sum(1 for r in results if r["sentiment"] == "neutral"),
        "negative": sum(1 for r in results if r["sentiment"] == "negative"),
    }
    return {"column_used": text_col, "summary": summary, "results": results}
