"""Local CPU shadow replay; aggregate output only. No service writes."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

from triage.data.loaders import load_priority_training_data
from triage.data.splits import split_rows
from triage.inference.routing import evaluate_replay

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def export(folder, target):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from onnxruntime.quantization import QuantType, quantize_dynamic

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = AutoModelForSequenceClassification.from_pretrained(
                folder, attn_implementation="eager", local_files_only=True
            )

        def forward(self, ids, mask):
            mask4d = (1.0 - mask[:, None, None, :].float()) * torch.finfo(torch.float32).min
            return self.model(input_ids=ids, attention_mask=mask4d).logits

    torch.set_num_threads(2)
    model = Classifier().eval()
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    x = tokenizer("Unable to log in", return_tensors="pt")
    fp = target / "fp32.onnx"
    quant = target / "int8.onnx"
    axes = {0: "batch", 1: "tokens"}
    torch.onnx.export(
        model,
        (x.input_ids, x.attention_mask),
        str(fp),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        str(fp),
        str(quant),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )
    return tokenizer, model, fp, quant


def main():
    import torch
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh private directory outside the repository")
    parser.add_argument("--rows", type=int, default=256)
    args = parser.parse_args()
    if args.rows < 32 or args.output.resolve().is_relative_to(ROOT):
        parser.error("Use at least 32 examples and an external directory")
    args.output.mkdir(parents=True, exist_ok=False)
    folder = MODELS / "transformer" / "priority_final"
    meta = json.loads((folder / "metadata.json").read_text())
    _, _, test, info = split_rows(load_priority_training_data(), "priority")
    baseline = json.loads((MODELS / "metadata.json").read_text())["priority"]
    if not info["split"] == meta["split"] == baseline["split"]:
        raise ValueError("Priority split mismatch")
    sample = test.sample(n=args.rows, random_state=42)
    texts = sample.text.tolist()
    truth = sample.label.tolist()
    labels = np.array(meta["labels"])
    pipeline = joblib.load(MODELS / "priority_model.joblib")["pipeline"]
    probs = pipeline.predict_proba(texts)
    base = pipeline.classes_[probs.argmax(axis=1)]
    print("Exporting", flush=True)
    tokenizer, model, fp, quant = export(folder, args.output)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sessions = {
        f.stem: ort.InferenceSession(str(f), opts, providers=["CPUExecutionProvider"])
        for f in (fp, quant)
    }
    scores = {name: [] for name in sessions}
    timings = {name: [] for name in sessions}
    result = {
        "rows": args.rows,
        "split": info["split"],
        "seed": 42,
        "runtime": ort.__version__,
        "threads": 2,
        "checkpoint_sha256": hashlib.sha256(
            (folder / "model.safetensors").read_bytes()
        ).hexdigest(),
    }
    for i, text in enumerate(texts):
        x = tokenizer(text, truncation=True, max_length=256, return_tensors="np")
        feeds = {k: x[k].astype(np.int64) for k in ("input_ids", "attention_mask")}
        if i < 5:
            with torch.no_grad():
                expected = model.model(
                    *[torch.from_numpy(t) for t in feeds.values()]
                ).logits.numpy()
            np.testing.assert_allclose(
                sessions["fp32"].run(None, feeds)[0], expected, rtol=1e-4, atol=1e-4
            )
        for name in list(sessions)[:: 1 if i % 2 else -1]:
            start = time.perf_counter()
            out = sessions[name].run(None, feeds)[0]
            if i >= 5:
                timings[name].append(1000 * (time.perf_counter() - start))
            scores[name].append(labels[out.argmax()])
    for path in (fp, quant):
        name = path.stem
        ms = np.asarray(timings[name])
        result[name] = {
            "bytes": path.stat().st_size,
            "p50_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)),
            "rows_s": 1000 / float(ms.mean()),
            "macro_f1": float(f1_score(truth, scores[name], average="macro", labels=labels)),
        }
    result["agreement"] = float(np.mean(np.array(scores["fp32"]) == scores["int8"]))
    result["shadow"] = evaluate_replay(truth, base, probs.max(axis=1), scores["int8"], labels)
    payload = json.dumps(result, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
