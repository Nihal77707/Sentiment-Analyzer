import json

import predict


def test_available_models_detects_optional_muril(monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "MODELS", tmp_path)
    (tmp_path / "baseline.joblib").touch()
    assert predict.available_models() == ["baseline"]

    muril = tmp_path / "muril"
    muril.mkdir()
    (muril / "config.json").write_text(json.dumps({}), encoding="utf-8")
    assert predict.available_models() == ["baseline", "muril"]
