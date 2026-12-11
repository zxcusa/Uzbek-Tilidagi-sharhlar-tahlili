"""Automated tests for Uzbek NLP (Latin & Cyrillic), ML explainability, and FastAPI endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app  # noqa: E402
from src.ml.preprocessing import extract_business_aspects, normalize_uzbek_text  # noqa: E402

client = TestClient(app)


def test_uzbek_normalization_latin_cyrillic_and_negation() -> None:
    raw_latin = "O‘qish va ovqatlar mazali emas, lekin do‘kon toza! https://example.com"
    norm_latin = normalize_uzbek_text(raw_latin)
    assert "o'qish" in norm_latin
    assert "mazali_emas" in norm_latin
    assert "lekin" in norm_latin
    assert "https" not in norm_latin

    raw_cyr = "Овқатлари жуда мазали эмас"
    norm_cyr = normalize_uzbek_text(raw_cyr)
    assert "ovqatlari" in norm_cyr
    assert "mazali_emas" in norm_cyr


def test_aspect_extraction_detects_food_and_speed_in_cyrillic() -> None:
    aspects = extract_business_aspects("Ош жуда мазали, лекин официант 20 дақиқа кечикди.")
    assert "Taom va ichimlik" in aspects
    assert "Xizmat va muomala" in aspects
    assert "Tezlik va yetkazib berish" in aspects


def test_root_html_and_dashboard_endpoints() -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert "GuestPulse" in root.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    dash = client.get("/api/dashboard")
    assert dash.status_code == 200
    payload = dash.json()
    assert payload["kpis"]["total_reviews"] == 660
    assert len(payload["category_breakdown"]) == 2
    assert "top_features" in payload["model_metrics"]
    assert "positive" in payload["model_metrics"]["top_features"]


def test_predict_endpoint_handles_latin_cyrillic_and_punctuation_guard() -> None:
    pos_res = client.post(
        "/api/predict",
        json={"text": "Овқатлари жуда мазали, хизмат аъло!"},
    )
    assert pos_res.status_code == 200
    assert pos_res.json()["sentiment"] == "positive"

    neg_res = client.post(
        "/api/predict",
        json={"text": "Ovqati umuman mazali emas, xizmat sekin va qo'pol."},
    )
    assert neg_res.status_code == 200
    assert neg_res.json()["sentiment"] == "negative"

    bad_res = client.post("/api/predict", json={"text": "??!!..."})
    assert bad_res.status_code == 400


def test_batch_csv_upload_with_semicolon_and_cp1251() -> None:
    csv_text = "review_text;rating\nOsh juda mazali!;5\nKassada navbat ko'p va xizmat yomon.;1\n"
    res = client.post(
        "/api/analyze-batch",
        files={"file": ("test_reviews.csv", csv_text.encode("cp1251"), "text/csv")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["summary"]["total"] == 2
    assert len(data["results"]) == 2
