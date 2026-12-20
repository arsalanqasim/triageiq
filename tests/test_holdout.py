"""Offline split and training regressions. No datasets or model downloads."""
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from triage.data.splits import split_rows
from triage.models import train


def example(target):
    data = pd.DataFrame({"text": [f"network failure {i}" for i in range(300)]})
    data["label"] = ["high", "critical", "low"] * 100
    if target == "category":
        data["labels"] = data.pop("label").map(lambda label: [label])
    return data


def test_order_independent_and_duplicate_safe():
    data = example("priority")
    data.loc[1, "text"] = " NETWORK  failure 0 "
    train_df, valid, test, info = split_rows(data, "priority")
    assert sum(info["split"]["rows"].values()) == len(data)
    assert split_rows(data, "priority")[-1] == info
    for left, right in zip((train_df, valid, test), split_rows(data[::-1], "priority")):
        assert set(left.index) == set(right.index)
        assert (0 in left.index) == (1 in left.index)
    with pytest.raises(ValueError, match="Empty split"):
        split_rows(data.iloc[:2], "priority")
    data.loc[test.index[0], "label"] = "unseen"
    with pytest.raises(ValueError, match="Unseen"):
        split_rows(data, "priority")


@pytest.mark.parametrize("target", ["category", "priority", "intent"])
def test_both_pipelines_share_holdout(monkeypatch, tmp_path, target):
    data = example(target)
    fit, valid, test, info = split_rows(data, target)
    if target == "priority":
        assert info["dataset"] == "dataset/priority_dataset.csv"
    loader = f"load_{target}_training_data"
    baseline = MagicMock()
    monkeypatch.setattr(train, loader, lambda limit: data)
    monkeypatch.setattr(train, "write_metadata", baseline)
    getattr(train, f"train_{target}")(path=tmp_path / "base.joblib")
    assert baseline.call_args.args[0][target]["split"] == info["split"]

    # Exercise the CLI training functions with in-memory doubles for optional
    # GPU libraries, preserving row identity to inspect Trainer inputs.
    path = Path(__file__).resolve().parents[1] / "scripts" / "train_transformer.py"
    spec = importlib.util.spec_from_file_location("training_cli", path)
    cli = importlib.util.module_from_spec(spec)
    for name in ("torch", "datasets", "transformers"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec.loader.exec_module(cli)

    def fake_dataset(columns):
        batch = MagicMock()
        batch.texts = columns["text"]
        batch.map.return_value = batch
        return batch

    cli.Dataset.from_dict.side_effect = fake_dataset
    setattr(cli, loader, lambda limit: data)
    cli.write_metadata = MagicMock()
    trainer = cli.Trainer.return_value
    trainer.evaluate.return_value = {"eval_macro_f1": 0.25}
    (tmp_path / f"{target}_final").mkdir()
    run = cli.train_multi_label if target == "category" else cli.train_single_label
    run(target, "mock-model", tmp_path)
    assert cli.Trainer.call_args.kwargs["train_dataset"].texts == fit["text"].tolist()
    assert cli.Trainer.call_args.kwargs["eval_dataset"].texts == valid["text"].tolist()
    trainer.evaluate.assert_called_once()
    assert trainer.evaluate.call_args.args[0].texts == test["text"].tolist()
    meta = cli.write_metadata.call_args.args[0][f"transformer_{target}"]
    assert meta["dataset"] == info["dataset"]
    assert meta["split"] == info["split"]
