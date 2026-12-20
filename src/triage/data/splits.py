"""Shared grouped holdout for both model families."""
import hashlib
import json


def split_rows(frame, target):
    """Assign identical normalized inputs together, independently of label/order."""
    source = {
        "category": ("dataset_13_labels.csv", "GitHub Issues (sharjeelyunus/github-issues-dataset)"),
        "priority": ("priority_dataset.csv", "GitHub Issues severity labels"),
        "intent": ("intent_dataset.csv", "Bitext Customer Support LLM Chatbot Training Dataset"),
    }
    filename, dataset_source = source[target]
    groups = {"train": [], "validation": [], "test": []}
    fingerprint = hashlib.sha256()
    label_field = "labels" if target == "category" else "label"
    for index, (text, label) in enumerate(
        frame[["text", label_field]].itertuples(index=False, name=None)
    ):
        key = " ".join(text.casefold().split())
        digest = hashlib.sha256(("triageiq-v2:" + key).encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") % 100
        part = "train" if bucket < 70 else "validation" if bucket < 80 else "test"
        groups[part].append(index)
        fingerprint.update(json.dumps([text, label, part]).encode() + b"\n")
    if not all(groups.values()):
        raise ValueError("Empty split. Increase the sample size or use more distinct texts.")
    train, validation, test = (frame.iloc[rows].copy() for rows in groups.values())

    def vocabulary(rows):
        values = rows[label_field]
        return {v for labels in values for v in labels} if target == "category" else set(values)

    if vocabulary(train) != vocabulary(frame):
        raise ValueError("Unseen held-out labels. Increase training coverage before fitting.")
    provenance = {
        "dataset": "dataset/" + filename,
        "dataset_source": dataset_source,
        "split": {
            "protocol": "triageiq-v2-sha256-text-70-10-20",
            "rows": {part: len(rows) for part, rows in groups.items()},
            "sha256": fingerprint.hexdigest(),
        },
    }
    return train, validation, test, provenance
