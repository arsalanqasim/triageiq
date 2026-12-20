# Reproduction and API releases

## Historical comparison

The checked-in results and models/registry.json record the original test-score ranking. They are archival. New benchmarks compute a per-task recommendation from validation macro F1 (tuned macro F1 for category) before evaluating that task on test. Split hashes must match every family. The benchmark never writes a serving registry. Do not use the existing test scores to tune the next version.

For the synthetic demo, follow the README. For research runs, start in a separate fresh clone after installation, without fixture generation. Obtain the prepared CSVs from authorized sources and place them directly under dataset/. The raw public datasets alone do not guarantee identical preparation. The exact prepared files are not redistributed. Use the recorded row counts and [normalized split fingerprints](../reports/v2-benchmark/split_manifest.json) to check identity before comparing to historical results.

| File | Required columns | Historical source and size |
| --- | --- | --- |
| dataset_13_labels.csv | title, body, labels-mapped | sharjeelyunus/github-issues-dataset, 106,909 issues with 13 mapped labels |
| priority_dataset.csv | title, body, priority | Same source, 106,909 issues. Severity critical, major and minor map to critical, high and low |
| intent_dataset.csv | text, intent | bitext/Bitext-customer-support-llm-chatbot-training-dataset, 26,872 utterances |

Do not run the legacy acquire_datasets.py against an existing data directory. It removes inputs and does not prepare all three files. Download the embedding encoder once for offline loading. The full efficiency benchmark uses Windows process instrumentation and requires a compatible environment. The transformer run downloads its base model if needed.

~~~powershell
pip install -e ".[transformers]"
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
python scripts/train_all.py
python scripts/train_embeddings.py --target all
python scripts/train_transformer.py --target all
python scripts/benchmark_v2.py
python scripts/build_v2_dashboard.py
~~~

The historical notebook optimizer and weight pointers were removed from the current checkout to avoid multi-GB LFS downloads. Older revisions still reference those files.

## Serving

Use only trusted local model files and a trusted writable registry directory. Install from a matched local training run and dataset. Use the default model paths. Use one release writer at a time. Retraining does not automatically change a deployed release.

~~~powershell
python -m triage.mlops.release install --version baseline1 --backend tfidf
$env:TRIAGEIQ_MODEL_BACKEND="registry"
python scripts/run_api.py
~~~

The installer copies all three models into a new immutable-by-convention directory, verifies the training split hashes and scores the actual prediction pipeline on validation only. Its release gate compares mean validation macro F1 over three targets to the current release. Ties pass. The API loads one whole backend per release. MiniLM is a benchmark-only family. Category serving includes top-three truncation and a fallback, so this score can differ from unrestricted multilabel benchmarking.

Use a unique version per release. After training another candidate, install it with a fresh version and backend. After promotion or rollback, restart every API worker in registry mode and check GET /health and POST /predict for the expected backend/version suffix. The serving digest is verified on startup. An already running worker keeps its in-memory predictor until restarted.

~~~powershell
python -m triage.mlops.release install --version candidate2 --backend transformer
# After a successful second promotion, to revert:
python -m triage.mlops.release rollback
~~~

Optional MLflow alias synchronization requires an existing matching model version under triageiq-bundle in MLFLOW_TRACKING_URI. After independently uploading and registering the bundle, add --sync --mlflow-version 3 to install (replace 3 with the real numeric version). Use --sync on rollback too. The local manifest is authoritative. Synchronization reads back the remote champion alias. Missing mappings, alias errors or a mismatch leave a visible sync status and the CLI returns nonzero when requested champion sync cannot be verified. Reconcile remote state before relying on aliases. Registration does not upload weights. The SQLite integration test exercises the actual model registry and aliases locally.
