import pytest

from triage import config
from triage.mlops.registry import ModelRegistry
from triage.mlops.release import NAME, install, load_active


@pytest.mark.asyncio
async def test_release_rollback_on_reload(api_client, api_headers, sample_ticket, monkeypatch):
    from triage.api import app as api

    registry = ModelRegistry(config.REGISTRY_PATH)
    monkeypatch.setattr(config, "MODEL_BACKEND", "registry")
    for version in ("release1", "release2", "release1"):
        if not registry.get_active(NAME) or version == "release2":
            assert install(registry, version, "tfidf")["promoted"]
        else:
            assert registry.rollback(NAME)["rolled_back"]
        api._predictor = api._load_predictor()
        result = await api_client.post("/predict", json=sample_ticket, headers=api_headers)
        assert result.status_code == 200
        assert result.json()["model_backend"].endswith(version)
    (config.REGISTRY_PATH.parent / "releases/release1/extra").touch()
    with pytest.raises(ValueError, match="digest"):
        load_active(config.REGISTRY_PATH)


def test_real_mlflow_roundtrip(tmp_path):
    from mlflow.tracking import MlflowClient

    uri = "sqlite:///" + (tmp_path / "tracking.db").as_posix()
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.create_registered_model(NAME)
    registry = ModelRegistry(tmp_path / "registry.json", tracking_uri=uri)
    for i in (1, 2):
        source = tmp_path / f"release{i}"
        source.mkdir()
        remote = client.create_model_version(NAME, source=source.as_uri())
        registry.register_model(NAME, f"local{i}", "tfidf", {"score": i}, "sha",
                                str(source), mlflow_version=str(remote.version))
        assert registry.promote_challenger(NAME, f"local{i}", "score")["promoted"]
        assert registry.get_active(NAME)["sync_status"] == "verified"
        assert str(client.get_model_version_by_alias(NAME, "champion").version) == str(i)
    assert registry.rollback(NAME)["rolled_back"]
    assert str(client.get_model_version_by_alias(NAME, "champion").version) == "1"
    with pytest.raises(ValueError, match="positive"):
        registry.register_model(NAME, "bogus", "tfidf", {}, "sha", "/x", mlflow_version="v2-tfidf")
    entry = registry.register_model(NAME, "missing", "tfidf", {}, "sha", "/x", mlflow_version="999")
    assert entry["sync_status"].startswith("failed:")


def test_invalid_dataset_blocks_release(tmp_path, monkeypatch):
    metadata = tmp_path / "metadata.json"
    metadata.write_text('{"category":{"split":{"sha256":"mismatch"}}}')
    monkeypatch.setattr(config, "METADATA_PATH", metadata)
    registry = ModelRegistry(tmp_path / "registry.json")
    with pytest.raises(ValueError, match="Split mismatch"):
        install(registry, "bad", "tfidf")
    assert registry.get_active(NAME) is None
