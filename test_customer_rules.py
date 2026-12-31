import classify_fresh_food_relevance as relevance
from classify_fresh_food_relevance import build_prompt, classify_row, explicit_non_fresh_exclusion_reason
from src.harmonize.customer_rules import (
    apply_customer_category_overrides,
    apply_customer_category_overrides_to_row,
    customer_exclusion_reason,
)


def test_customer_category_overrides_assign_requested_categories():
    assert apply_customer_category_overrides("sonstiges", product_name="Erbsen tiefgefroren") == "tk"
    assert apply_customer_category_overrides("fisch", product_name="Friesenkrone Heringssalat") == "mopro"
    assert apply_customer_category_overrides("fleisch", product_name="Delikatess Bacon") == "wurst"
    assert apply_customer_category_overrides("sonstiges", product_name="Rostbratwürste") == "wurst"


def test_customer_category_overrides_move_glass_and_can_to_other():
    assert apply_customer_category_overrides("wurst", product_name="Hot Dog Würstchen", unit="glas") == "sonstiges"
    assert apply_customer_category_overrides("mopro", product_name="Kondensmilch Dose") == "sonstiges"


def test_customer_exclusions_block_wine_in_other_and_blocked_brands():
    wine_row = apply_customer_category_overrides_to_row(
        {"category": "sonstiges", "product_name": "Wein trocken"}
    )
    assert customer_exclusion_reason(wine_row) == "Wine"

    assert customer_exclusion_reason({"category": "tk", "product_name": "Iglo Rahmspinat"}) == "Blocked brand"
    assert customer_exclusion_reason({"category": "mopro", "brand": "ja!", "product_name": "Milch"}) == "Blocked brand"


def test_all_relevance_rows_use_flash_high(monkeypatch, tmp_path):
    import csv
    from unittest.mock import Mock

    rows = [
        ("tk", "Iglo Gemüse tiefgefroren"),
        ("fisch", "Delikatess-Sahne-Heringsfilets"),
        ("fleisch", "Schweinelachs"),
        ("sonstiges", "EDEKA Kokosmilch"),
        ("sonstiges", "Red Bull"),
    ]
    source = tmp_path / "input.csv"
    with source.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "product_name"])
        writer.writerows(rows)

    session = Mock()
    session.post.return_value.json.return_value = {
        "choices": [{"message": {"content": "Nein|Modellurteil"}}]
    }
    monkeypatch.setattr(relevance, "get_session", lambda: session)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unused")
    path, yes, no = relevance.run_relevance_classification(source, workers=1)
    assert (yes, no) == (0, len(rows))
    assert session.post.call_count == len(rows)
    for call, (category, name) in zip(session.post.call_args_list, rows, strict=True):
        payload = call.kwargs["json"]
        assert payload["model"] == "deepseek-flash"
        assert payload["thinking"] == {"type": "enabled"}
        assert payload["reasoning_effort"] == "high"
        assert payload["max_tokens"] == 1024
        assert payload["messages"][1]["content"] == build_prompt(
            {"category": category, "product_name": name}
        )
    with path.open(encoding="utf-8-sig") as f:
        assert [x["Reason"] for x in csv.DictReader(f)] == ["Modellurteil"] * len(rows)


def test_non_fresh_exclusions_cover_customer_feedback_examples():
    examples = [
        ({"category": "fisch", "product_name": "Delikatess-Sahne-Heringsfilets"}, "Prepared Fish"),
        ({"category": "fleisch", "product_name": "Marinierte Schweinesteaks"}, "Prepared"),
        ({"category": "obst_gemuese", "product_name": "Pizzasauce"}, "Sauce"),
        ({"category": "obst_gemuese", "product_name": "Guacamole"}, "Dip"),
        ({"category": "obst_gemuese", "product_name": "Gewürzgurken"}, "Preserved"),
        ({"category": "sonstiges", "product_name": "Toilettenpapier"}, "Non Food"),
    ]

    for row, reason in examples:
        assert explicit_non_fresh_exclusion_reason(row) == reason


def test_legacy_relevance_decisions_for_benchmark():
    assert relevance.legacy_relevance_decision(
        {"category": "fisch", "product_name": "Delikatess-Sahne-Heringsfilets"}
    ) == ("Nein", "Prepared Fish")
    assert relevance.legacy_relevance_decision(
        {"category": "tk", "product_name": "Iglo Gemüse tiefgefroren"}
    ) == ("Nein", "Blocked brand")


def test_classify_row_defaults_to_yes_when_deepseek_output_is_truncated(monkeypatch):
    monkeypatch.setattr(
        relevance,
        "call_deepseek",
        lambda **_kwargs: {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": "",
                        "reasoning_content": "The output budget ended before the final answer.",
                    },
                }
            ]
        },
    )

    index, label, reason = classify_row(
        150,
        {"category": "sonstiges", "product_name": "Paprikastreifen- oder Würfel-Mix"},
        api_key="unused",
        model="deepseek-v4-flash",
        base_url="https://unused.invalid",
        timeout_seconds=1,
        max_retries=3,
    )

    assert index == 150
    assert label == "Ja"
    assert reason == "LLM Fallback"


def test_relevance_prompt_mentions_customer_feedback_negative_examples():
    prompt = build_prompt({"category": "obst_gemuese", "product_name": "Guacamole"})

    assert "Delikatess-Sahne-Heringsfilets => Nein|Prepared Fish" in prompt
    assert "Pizzasauce => Nein|Sauce" in prompt
    assert "Guacamole => Nein|Dip" in prompt
    assert "Gewürzgurken => Nein|Preserved" in prompt
    assert "Toilettenpapier => Nein|Non Food" in prompt
