"""Offline regression tests for the Gemini extraction and relevance paths."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.config import load_config
from src.extract import vision
from src.extract.prompts import get_extraction_prompt, RELEVANCE_SYSTEM_PROMPT


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "_settings", vision._settings.copy())
    monkeypatch.setattr(vision, "_client", None)
    monkeypatch.setattr(vision.genai, "Client", Mock())
    monkeypatch.setattr(vision.time, "sleep", Mock())
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_RELEVANCE_MODEL", raising=False)
    monkeypatch.setattr("src.config.load_dotenv", lambda: None)
    settings = load_config().vision_api
    vision.configure_gemini(
        "mock", model_name=settings.model, relevance_model=settings.relevance_model,
        max_retries=2, temperature=settings.temperature, min_request_interval_seconds=0,
    )
    image = tmp_path / "page.png"
    image.write_bytes(b"fixture")
    return str(image), vision._client.models.generate_content


def response(payload):
    return SimpleNamespace(text=json.dumps(payload))


def test_flash_extraction_and_relevance_use_independent_settings(configured):
    image, generate = configured
    item = {"product_name": "Birnen", "price": 1.99, "price_is_net": True}
    generate.side_effect = [response({"products": [item]}), response({"is_relevant": True})]
    assert vision.extract_products_from_image(image, "edeka") == [item]
    req = generate.call_args.kwargs
    assert req["model"] == "gemini-3.8-flash"
    assert req["contents"][0] == get_extraction_prompt("edeka")
    assert req["contents"][1].inline_data.data == b"fixture"
    assert req["config"].thinking_config.thinking_level == "LOW"
    assert req["config"].temperature is None
    assert req["config"].max_output_tokens == 8192
    assert req["config"].response_mime_type == "application/json"

    assert vision.analyze_image_json(
        image, "relevance", RELEVANCE_SYSTEM_PROMPT, operation="document_relevance"
    ) == {"is_relevant": True}
    req = generate.call_args.kwargs
    assert req["model"] == "gemini-2.5-flash"
    assert req["config"].thinking_config is None
    assert req["config"].temperature == 0.1


@pytest.mark.parametrize("data", [[], {"products": []}])
def test_empty_page_is_valid(configured, data):
    image, generate = configured
    generate.return_value = response(data)
    assert vision.extract_products_from_image(image, "metro") == []
    generate.assert_called_once()


@pytest.mark.parametrize("invalid", [{}, {"products": None}, {"products": ["not a product"]}])
def test_malformed_extraction_is_retried(configured, invalid):
    image, generate = configured
    item = {"product_name": "Äpfel", "price": 4.99}
    generate.side_effect = [response(invalid), response([item])]
    assert vision.extract_products_from_image(image, "handelshof") == [item]
    assert generate.call_count == 2


def test_overrides(configured, monkeypatch):
    image, generate = configured
    monkeypatch.setenv("GEMINI_MODEL", "legacy")
    cfg = load_config().vision_api
    assert cfg.model == cfg.relevance_model == "legacy"
    monkeypatch.setenv("GEMINI_RELEVANCE_MODEL", "preview")
    assert load_config().vision_api.relevance_model == "preview"
    item = {"product_name": "Milch", "price": 0.99}
    generate.return_value = response(item)
    assert vision.extract_products_from_image(image, "selgros", model_name="legacy") == [item]
    assert generate.call_args.kwargs["config"].thinking_config is None
