"""Generate deterministic synthetic CSV fixtures for CI training and tests.

Creates the three dataset CSVs expected by TriageIQ's training pipeline only if
they do not already exist (unless ``--force`` is supplied):

  - dataset/dataset_13_labels.csv  (~600 rows, 13 multi-label categories)
  - dataset/priority_dataset.csv   (~600 rows, 3 priority classes)
  - dataset/intent_dataset.csv     (810 rows, 27 Bitext customer support intents)

Run:
  python scripts/generate_ci_fixtures.py
  python scripts/generate_ci_fixtures.py --output-dir /tmp/ci_data --force
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "bug": ["crash", "traceback", "exception", "regression", "broken"],
    "build_ci_cd": ["pipeline", "github actions", "docker build", "workflow", "deploy"],
    "compatibility": ["windows", "python 3.10", "safari", "legacy api", "arm64"],
    "documentation": ["readme", "docstring", "guide", "typo", "tutorial"],
    "feature_request": ["dark mode", "export csv", "enhancement", "shortcut", "support"],
    "integration_api": ["webhook", "rest api", "oauth", "endpoint", "graphql"],
    "maintenance_data": ["migration", "cleanup", "schema", "backfill", "archive"],
    "performance": ["slow query", "latency", "memory leak", "timeout", "cpu spike"],
    "question": ["how to", "clarify", "usage question", "example", "best practice"],
    "security_access": ["rbac", "vulnerability", "permission denied", "token leak", "xss"],
    "setup_config": ["env var", "install", "config file", "virtualenv", "startup"],
    "testing": ["pytest", "flaky test", "coverage", "mocking", "fixture"],
    "ui_ux": ["button alignment", "modal", "responsive", "contrast", "tooltip"],
}

PRIORITY_TEMPLATES: dict[str, list[str]] = {
    "critical": ["production outage", "data loss", "security breach", "service down"],
    "high": ["major blocker", "checkout failing", "login broken", "severe regression"],
    "low": ["minor typo", "cosmetic tweak", "nice to have", "small polish"],
}

INTENT_PHRASES: dict[str, list[str]] = {
    "cancel_order": ["cancel my order", "stop order shipment"],
    "change_order": ["modify my order items", "update order quantity"],
    "change_shipping_address": ["change delivery address", "update shipping location"],
    "check_cancellation_fee": ["cancellation fee amount", "cost to cancel order"],
    "check_invoice": ["review my invoice details", "check billing statement"],
    "check_payment_methods": ["accepted payment methods", "can i pay with paypal"],
    "check_refund_policy": ["refund policy rules", "how do refunds work"],
    "complaint": ["file a formal complaint", "unhappy with service quality"],
    "contact_customer_service": ["reach customer service", "support contact number"],
    "contact_human_agent": ["talk to human agent", "connect me to representative"],
    "create_account": ["sign up new account", "register user profile"],
    "delete_account": ["delete my account permanently", "close user account"],
    "delivery_options": ["available shipping options", "express delivery choices"],
    "delivery_period": ["how long does delivery take", "estimated shipping window"],
    "edit_account": ["edit account details", "update profile information"],
    "get_invoice": ["download latest invoice", "send me pdf invoice"],
    "get_refund": ["request full refund", "refund my last purchase"],
    "newsletter_subscription": ["manage newsletter emails", "unsubscribe from newsletter"],
    "payment_issue": ["card payment declined", "transaction failed at checkout"],
    "place_order": ["place a new order", "complete product purchase"],
    "recover_password": ["forgot my password reset", "recover locked account password"],
    "registration_problems": ["cannot finish registration", "signup verification error"],
    "review": ["leave a product review", "submit customer rating"],
    "set_up_shipping_address": ["add new shipping address", "configure delivery address"],
    "switch_account": ["switch between accounts", "change active user profile"],
    "track_order": ["track my package status", "where is my order"],
    "track_refund": ["check refund status", "when will refund arrive"],
}

CATEGORY_ROWS = 600
PRIORITY_ROWS = 600
INTENT_ROWS_PER_CLASS = 30
SEED = 42


def _write_category_csv(path: Path, rng: random.Random) -> int:
    categories = list(CATEGORY_KEYWORDS.keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["title", "body", "labels-mapped"])
        writer.writeheader()
        for idx in range(CATEGORY_ROWS):
            primary = categories[idx % len(categories)]
            labels = [primary]
            if idx % 3 == 0:
                secondary = categories[(idx + 4) % len(categories)]
                if secondary != primary:
                    labels.append(secondary)
            kw1 = rng.choice(CATEGORY_KEYWORDS[labels[0]])
            kw2 = rng.choice(CATEGORY_KEYWORDS[labels[-1]])
            title = f"{primary.replace('_', ' ')} report {idx}: {kw1}"
            body = (
                f"Observed {kw1} and {kw2} during synthetic CI run {idx} "
                f"affecting module component_{idx % 17} version {idx % 9}."
            )
            writer.writerow(
                {
                    "title": title,
                    "body": body,
                    "labels-mapped": repr(labels),
                }
            )
    return CATEGORY_ROWS


def _write_priority_csv(path: Path, rng: random.Random) -> int:
    priorities = list(PRIORITY_TEMPLATES.keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["title", "body", "priority"])
        writer.writeheader()
        for idx in range(PRIORITY_ROWS):
            priority = priorities[idx % len(priorities)]
            phrase = rng.choice(PRIORITY_TEMPLATES[priority])
            title = f"{priority} ticket {idx}: {phrase}"
            body = (
                f"Severity assessment for synthetic CI ticket {idx} indicates {phrase} "
                f"impacting service cluster_{idx % 13} node_{idx % 7}."
            )
            writer.writerow({"title": title, "body": body, "priority": priority})
    return PRIORITY_ROWS


def _write_intent_csv(path: Path, rng: random.Random) -> int:
    intents = list(INTENT_PHRASES.keys())
    total = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "intent"])
        writer.writeheader()
        for intent in intents:
            phrases = INTENT_PHRASES[intent]
            for idx in range(INTENT_ROWS_PER_CLASS):
                phrase = phrases[idx % len(phrases)]
                polite = rng.choice(["please", "could you", "i need to", "help me"])
                text = f"{polite} {phrase} for reference number ci-{intent}-{idx}"
                writer.writerow({"text": text, "intent": intent})
                total += 1
    return total


def generate_fixtures(output_dir: Path, force: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    targets = [
        ("dataset_13_labels.csv", _write_category_csv),
        ("priority_dataset.csv", _write_priority_csv),
        ("intent_dataset.csv", _write_intent_csv),
    ]
    for filename, writer in targets:
        dest = output_dir / filename
        if dest.exists() and not force:
            print(f"SKIP {dest} (already exists; pass --force to overwrite)")
            continue
        count = writer(dest, rng)
        print(f"WROTE {dest} ({count} rows)")


def main() -> None:
    default_dir = Path(__file__).resolve().parents[1] / "dataset"
    parser = argparse.ArgumentParser(description="Generate synthetic CI CSV fixtures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_dir,
        help="Directory where fixture CSVs will be written.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing dataset CSV files.",
    )
    args = parser.parse_args()
    generate_fixtures(args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
