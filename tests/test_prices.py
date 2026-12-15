"""Price table coverage for configured and baseline models."""

import ast
import json
from decimal import Decimal
from pathlib import Path

from qr.latency import cost
from qr.prices import PRICES, READ_DATE, SOURCE_URL, prices_for

ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B": (0.06, 0.24),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": (0.10, 0.30),
    "zai-org/GLM-5.3-Flash": (0.15, 0.50),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30, 1.20),
    "moonshotai/Kimi-K3.1-Pro": (2.00, 10.00),
}


def config_models(path):
    """Collect model IDs assigned to MODEL-like names in a config module."""
    if not path.is_file():
        return set()
    models = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        if not any("MODEL" in name.upper() for name in names):
            continue
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            models.add(value.value)
        elif isinstance(value, (ast.List, ast.Tuple, ast.Set)):
            models.update(
                item.value
                for item in value.elts
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            )
    return models


def baseline_models(path):
    """Collect declared and recorded model IDs from a latency baseline."""
    if not path.is_file():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "baseline must be a JSON object"
    declared = data.get("models", [])
    assert isinstance(declared, list) and all(isinstance(model, str) for model in declared)
    records = data.get("records", [])
    assert isinstance(records, list)
    models = set(declared)
    for record in records:
        assert isinstance(record, dict)
        if record.get("model") is not None:
            assert isinstance(record["model"], str)
            models.add(record["model"])
    return models


def test_every_configured_model_has_a_price():
    used = config_models(ROOT / "qr/config.py") | baseline_models(
        ROOT / "docs/latency_baseline.json"
    )
    missing = sorted(model for model in used if model not in PRICES)
    assert not missing, f"Models without a price entry: {', '.join(missing)}"


def test_price_table_matches_listed_models():
    assert set(PRICES) == set(EXPECTED)
    for model, (input_rate, output_rate) in EXPECTED.items():
        assert PRICES[model]["input"] == input_rate
        assert PRICES[model]["output"] == output_rate
    assert SOURCE_URL == "https://tokenfactory.nebius.com/model-catalog.md"
    assert READ_DATE == "2026-12-15"


def test_prices_work_without_override(monkeypatch):
    monkeypatch.delenv("QR_PRICE_JSON", raising=False)
    rates = prices_for(["openai/gpt-oss-120b"])
    assert rates == {"openai/gpt-oss-120b": (Decimal("0.15"), Decimal("0.6"))}


def test_override_is_optional_and_merges(monkeypatch):
    override = {"openai/gpt-oss-120b": {"input": 1, "output": 2}}
    monkeypatch.setenv("QR_PRICE_JSON", json.dumps(override))
    rates = prices_for(["openai/gpt-oss-120b", "zai-org/GLM-5.3-Flash"])
    assert rates["openai/gpt-oss-120b"] == (Decimal(1), Decimal(2))
    assert rates["zai-org/GLM-5.3-Flash"] == (Decimal("0.15"), Decimal("0.5"))


def test_missing_model_cost_is_unknown(monkeypatch):
    monkeypatch.delenv("QR_PRICE_JSON", raising=False)
    assert prices_for(["missing/model"]) == {"missing/model": None}
    assert cost(None, 100, 100) is None
