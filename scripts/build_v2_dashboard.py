"""Build a self-contained offline HTML dashboard for the TriageIQ v2 benchmark.

Reads:
  - reports/v2-benchmark/benchmark_results.json
  - reports/v2-benchmark/split_manifest.json
  - models/registry.json (optional)

Writes:
  - reports/v2-benchmark/dashboard.html

Usage:
  python scripts/build_v2_dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "reports" / "v2-benchmark" / "benchmark_results.json"
MANIFEST_PATH = ROOT / "reports" / "v2-benchmark" / "split_manifest.json"
REGISTRY_PATH = ROOT / "models" / "registry.json"
OUTPUT_PATH = ROOT / "reports" / "v2-benchmark" / "dashboard.html"


def build_html(results: dict, manifest: dict, registry: dict | None) -> str:
    payload = json.dumps(
        {
            "results": results,
            "manifest": manifest,
            "registry": registry or {},
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TriageIQ v2 · Model Comparison &amp; MLOps Benchmark</title>
<style>
  :root {{
    --bg: #f4f6f4;
    --surface: #ffffff;
    --surface-soft: #eef3f1;
    --ink: #13283c;
    --muted: #4b6173;
    --line: #d4dfdc;
    --accent: #00665e;
    --tfidf: #2b6cb0;
    --embed: #9f7aea;
    --distil: #00665e;
    --warn: #b45309;
    --warn-bg: #fef3c7;
    --ok: #065f46;
    --ok-bg: #d1fae5;
    --bad: #9a3412;
    --bad-bg: #ffedd5;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font: 15px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }}
  .wrap {{
    max-width: 1120px;
    margin: 0 auto;
    padding: 32px 20px 64px;
  }}
  header {{
    border-top: 5px solid var(--accent);
    padding: 20px 0 24px;
  }}
  .eyebrow {{
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
  }}
  h1 {{
    margin: 10px 0 8px;
    font: 600 clamp(28px, 4.4vw, 44px)/1.12 Georgia, "Times New Roman", serif;
    letter-spacing: -0.02em;
  }}
  .subtitle {{
    color: var(--muted);
    max-width: 780px;
    margin: 0;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
    margin: 20px 0 24px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi-label {{
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }}
  .kpi-val {{
    margin-top: 4px;
    font-size: 22px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
  }}
  .kpi-sub {{
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.03em;
  }}
  .badge-ok {{ background: var(--ok-bg); color: var(--ok); }}
  .badge-warn {{ background: var(--warn-bg); color: var(--warn); }}
  .badge-bad {{ background: var(--bad-bg); color: var(--bad); }}
  section {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
  }}
  h2 {{
    margin: 0 0 6px;
    font: 600 22px/1.25 Georgia, "Times New Roman", serif;
  }}
  .sec-lead {{
    margin: 0 0 18px;
    color: var(--muted);
    font-size: 14px;
  }}
  .audit-box {{
    background: var(--surface-soft);
    border-left: 4px solid var(--accent);
    padding: 14px 16px;
    border-radius: 6px;
    font-size: 14px;
  }}
  .audit-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 12px;
    margin-top: 14px;
  }}
  .audit-card {{
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 12px 14px;
    font-size: 13px;
  }}
  .audit-card strong {{ display: block; margin-bottom: 4px; color: var(--ink); }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 16px;
  }}
  .tab-btn {{
    appearance: none;
    border: 1px solid var(--line);
    background: var(--surface-soft);
    color: var(--ink);
    padding: 7px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }}
  .tab-btn.active {{
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }}
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
    font-variant-numeric: tabular-nums;
  }}
  th, td {{
    padding: 9px 10px;
    border-bottom: 1px solid var(--line);
    text-align: right;
    white-space: nowrap;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{
    background: var(--surface-soft);
    font-size: 12px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .ci-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 10px;
    margin-top: 16px;
  }}
  .ci-card {{
    border: 1px solid var(--line);
    background: #fafcfb;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
  }}
  .ci-card .delta {{
    font-size: 18px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }}
  .delta.pos {{ color: var(--ok); }}
  .delta.neg {{ color: var(--bad); }}
  .bar-chart {{ display: grid; gap: 10px; margin-top: 10px; }}
  .bar-row {{
    display: grid;
    grid-template-columns: 150px 1fr;
    gap: 12px;
    align-items: center;
    font-size: 13px;
  }}
  .bar-label {{ font-weight: 600; color: var(--ink); overflow: hidden; text-overflow: ellipsis; }}
  .bar-group {{ display: grid; gap: 4px; }}
  .bar-track {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .bar-bg {{
    flex: 1;
    height: 11px;
    background: #e6ecea;
    border-radius: 99px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 99px;
  }}
  .bar-val {{
    width: 48px;
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    color: var(--muted);
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 10px;
  }}
  .dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    margin-right: 5px;
    vertical-align: middle;
  }}
  .mlops-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
  }}
  .mlops-card {{
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 13px 14px;
    background: #fafcfb;
    font-size: 13px;
  }}
  .mlops-card strong {{ display: block; margin-bottom: 4px; color: var(--accent); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }}
  footer {{
    color: var(--muted);
    font-size: 12.5px;
    margin-top: 24px;
    text-align: center;
  }}
  @media (max-width: 640px) {{
    .bar-row {{ grid-template-columns: 1fr; gap: 4px; }}
    section {{ padding: 16px; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="eyebrow">TriageIQ v2 &nbsp;/&nbsp; Benchmark &amp; MLOps Evaluation Report</div>
    <h1>Grouped 3-way NLP evaluation &amp; serving trade-offs</h1>
    <p class="subtitle">
      Compares TF-IDF + LogisticRegression, frozen MiniLM-L12-v2 embeddings, and fine-tuned
      DistilBERT (<code>bf16</code>) across identical SHA-256 grouped test partitions with
      validation-only threshold tuning, paired 95% bootstrap intervals, and real CPU/GPU latency measurements.
    </p>
  </header>

  <div class="kpi-grid" id="kpi-grid"></div>

  <section>
    <h2>1. v1 &rarr; v2 Leakage &amp; Data Integrity Audit</h2>
    <p class="sec-lead">
      Original v1 artifacts and metrics are preserved in git history for honesty; v2 repairs the
      evaluation protocol so all three model families compete on identical locked test rows.
    </p>
    <div class="audit-box">
      <strong>Root issues found and fixed in v2:</strong>
      <ul style="margin:8px 0 0;padding-left:20px;">
        <li><strong>Test-set checkpoint selection leakage (v1):</strong> <code>train_transformer.py</code> selected checkpoints against the test split. Fixed with a dedicated 70/10/20 grouped split (<code>triageiq-v2-sha256-text-70-10-20</code>) where checkpoints and thresholds see <em>only</em> train and validation.</li>
        <li><strong>Exact duplicate leakage:</strong> Bitext intent contained <strong>2,598</strong> normalized duplicate rows (24,274 unique of 26,872); GitHub datasets contained <strong>165–167</strong>. Normalized text hashing now forces identical inputs into one partition.</li>
        <li><strong>Broken v1 transformer runs:</strong> Earlier local artifacts trained on a 500-row slice / mismatched 5-intent &amp; 4-priority schema, recording Macro F1 of <code>0.000</code> (category), <code>0.120</code> (priority), and <code>0.069</code> (intent). All three targets were retrained end-to-end on full datasets on RTX 4060.</li>
      </ul>
    </div>
    <div class="audit-grid" id="split-grid"></div>
  </section>

  <section>
    <h2>2. 3-Way Model Comparison (Locked Test Splits)</h2>
    <p class="sec-lead">
      Switch tasks below to inspect primary metrics, paired 95% bootstrap confidence intervals
      (5,000 resamples, seed 42), and default vs. validation-tuned thresholds.
    </p>
    <div class="tabs" id="task-tabs"></div>
    <div class="table-wrap" id="task-table"></div>
    <div class="ci-grid" id="ci-grid"></div>
  </section>

  <section>
    <h2>3. Per-Class F1 Breakdown (Category: 13 GitHub Labels)</h2>
    <p class="sec-lead">
      Toggle between validation-tuned thresholds and default 0.50 cutoffs to inspect rare-label
      gains on <code>security_access</code>, <code>setup_config</code>, and <code>maintenance_data</code>.
    </p>
    <div class="tabs" id="cat-mode-tabs"></div>
    <div class="legend">
      <span><i class="dot" style="background:var(--tfidf)"></i>TF-IDF + OvR LogReg</span>
      <span><i class="dot" style="background:var(--embed)"></i>Frozen MiniLM-L12-v2</span>
      <span><i class="dot" style="background:var(--distil)"></i>Fine-tuned DistilBERT (bf16)</span>
    </div>
    <div class="bar-chart" id="cat-chart"></div>
  </section>

  <section>
    <h2>4. Efficiency, Memory &amp; Dual-Backend Serving Trade-Off</h2>
    <p class="sec-lead">
      End-to-end latency across all three targets (category + priority + intent). DistilBERT wins
      statistically significantly on every task, while TF-IDF is <strong>47&times; faster on CPU</strong>
      and <strong>66&times; smaller on disk</strong>.
    </p>
    <div class="table-wrap" id="eff-table"></div>
    <p style="font-size:12px;color:var(--muted);margin:10px 0 0;">
      *MiniLM disk size covers classification heads only; encoder weights (~471 MB) are shared from HuggingFace cache.
      &dagger;DistilBERT loads <code>model.safetensors</code> via OS memory-mapping (<code>mmap</code>), so private RSS delta understates mapped file pages.
    </p>
  </section>

  <section>
    <h2>5. MLOps Platform &amp; Historical Registry</h2>
    <p class="sec-lead">
      Historical registry snapshot only. These old labels were assigned from test scores. Current deployments require separate validation and a worker restart.
    </p>
    <div class="mlops-grid" id="mlops-grid"></div>
    <div class="table-wrap" style="margin-top:16px;" id="registry-table"></div>
  </section>

  <footer id="report-footer"></footer>
</div>

<script>
const DATA = {payload};
const R = DATA.results;
const M = DATA.manifest;
const REG = DATA.registry;

const pct = v => (v * 100).toFixed(2) + "%";
const num = (v, d = 3) => (v == null ? "—" : Number(v).toFixed(d));
const signed = (v, d = 4) => (v >= 0 ? "+" : "") + Number(v).toFixed(d);

function renderKPIs() {{
  const totalRows = Object.values(M.targets).reduce((s, t) => s + t.rows_total, 0);
  const allMatch = Object.values(M.targets).every(t => t.all_families_match_live);
  const tBest = R.targets;
  const tfidfCpu = R.efficiency.tfidf.cpu.single_ticket_e2e.p50_ms;
  const trCpu = R.efficiency.transformer.cpu.single_ticket_e2e.p50_ms;
  const speedup = (trCpu / tfidfCpu).toFixed(0);
  const cards = [
    ["Total Rows Evaluated", totalRows.toLocaleString(), "240k+ tickets across 3 datasets"],
    ["Split Integrity", allMatch ? "VERIFIED" : "CHECK", "Identical SHA-256 across 3 families", allMatch ? "badge-ok" : "badge-bad"],
    ["DistilBERT Priority F1", num(tBest.priority.families.transformer.metrics.macro_f1), "+0.062 vs TF-IDF (v1 was 0.120)"],
    ["DistilBERT Category F1", num(tBest.category.families.transformer.metrics.tuned_macro_f1), "Tuned macro F1 (+0.023 vs TF-IDF)"],
    ["DistilBERT Intent F1", num(tBest.intent.families.transformer.metrics.macro_f1), "27 Bitext classes (+0.024 vs TF-IDF)"],
    ["CPU Speedup (TF-IDF)", speedup + "x faster", `${{num(tfidfCpu, 1)}} ms vs ${{num(trCpu, 1)}} ms p50`],
  ];
  document.getElementById("kpi-grid").innerHTML = cards.map(([l, v, s, b]) => `
    <div class="kpi">
      <div class="kpi-label">${{l}}</div>
      <div class="kpi-val">${{b ? `<span class="badge ${{b}}" style="font-size:14px;">${{v}}</span>` : v}}</div>
      <div class="kpi-sub">${{s}}</div>
    </div>`).join("");
}}

function renderSplits() {{
  const grid = document.getElementById("split-grid");
  grid.innerHTML = Object.entries(M.targets).map(([name, info]) => `
    <div class="audit-card">
      <strong>${{name.toUpperCase()}} <span class="badge badge-ok">${{info.all_families_match_live ? "SHA Match" : "Mismatch"}}</span></strong>
      <div>Rows: <b>${{info.rows_total.toLocaleString()}}</b> (train ${{info.split.rows.train.toLocaleString()}} / val ${{info.split.rows.validation.toLocaleString()}} / test ${{info.split.rows.test.toLocaleString()}})</div>
      <div class="mono" style="margin-top:4px;color:var(--muted);word-break:break-all;">${{info.split.sha256.slice(0, 24)}}&hellip;</div>
    </div>`).join("");
}}

let activeTask = "category";
function renderTaskSection() {{
  const names = {{
    category: "Category (13 multi-label)",
    priority: "Priority (3-class severity)",
    intent: "Intent (27-class Bitext)",
  }};
  document.getElementById("task-tabs").innerHTML = Object.keys(names).map(k =>
    `<button class="tab-btn ${{k === activeTask ? "active" : ""}}" data-task="${{k}}">${{names[k]}}</button>`
  ).join("");
  document.querySelectorAll("#task-tabs .tab-btn").forEach(btn => {{
    btn.onclick = () => {{ activeTask = btn.dataset.task; renderTaskSection(); }};
  }});

  const t = R.targets[activeTask];
  const famLabel = {{ tfidf: "TF-IDF + LogReg", embeddings: "Frozen MiniLM-L12-v2", transformer: "Fine-tuned DistilBERT (bf16)" }};
  const trainSec = R.training_seconds[activeTask] || {{}};
  let rowsHtml = "";
  let headHtml = "";

  if (activeTask === "category") {{
    headHtml = "<tr><th>Model Family</th><th>Default Micro F1</th><th>Default Macro F1</th><th>Tuned Micro F1</th><th>Tuned Macro F1</th><th>Train Time</th></tr>";
    rowsHtml = ["tfidf", "embeddings", "transformer"].map(f => {{
      const m = t.families[f].metrics;
      const secs = f === "tfidf" ? "~87s (all 3)" : (trainSec[f] ? `${{Number(trainSec[f]).toFixed(0)}}s` : "—");
      return `<tr>
        <td><b>${{famLabel[f]}}</b></td>
        <td>${{num(m.micro_f1, 4)}}</td>
        <td>${{num(m.macro_f1, 4)}}</td>
        <td><b>${{num(m.tuned_micro_f1, 4)}}</b></td>
        <td><b>${{num(m.tuned_macro_f1, 4)}}</b></td>
        <td>${{secs}}</td>
      </tr>`;
    }}).join("");
  }} else {{
    headHtml = "<tr><th>Model Family</th><th>Accuracy</th><th>Macro F1</th><th>Weighted F1</th><th>Train Time</th></tr>";
    rowsHtml = ["tfidf", "embeddings", "transformer"].map(f => {{
      const m = t.families[f].metrics;
      const secs = f === "tfidf" ? "~87s (all 3)" : (trainSec[f] ? `${{Number(trainSec[f]).toFixed(0)}}s` : "—");
      return `<tr>
        <td><b>${{famLabel[f]}}</b></td>
        <td>${{pct(m.accuracy)}}</td>
        <td><b>${{num(m.macro_f1, 4)}}</b></td>
        <td>${{num(m.weighted_f1, 4)}}</td>
        <td>${{secs}}</td>
      </tr>`;
    }}).join("");
  }}
  document.getElementById("task-table").innerHTML = `<table><thead>${{headHtml}}</thead><tbody>${{rowsHtml}}</tbody></table>`;

  const ciMap = activeTask === "category" ? t.paired_bootstrap_95.tuned_macro_f1 : t.paired_bootstrap_95.macro_f1;
  const ciTitle = activeTask === "category" ? "Tuned Macro F1" : "Macro F1";
  document.getElementById("ci-grid").innerHTML = Object.entries(ciMap).map(([pair, s]) => {{
    const cls = s.delta >= 0 ? "pos" : "neg";
    return `<div class="ci-card">
      <div style="font-size:12px;color:var(--muted);">${{pair.replaceAll("_", " ")}} (${{ciTitle}})</div>
      <div class="delta ${{cls}}">${{signed(s.delta, 4)}}</div>
      <div style="font-size:12px;color:var(--muted);">95% CI: [${{signed(s.ci_95_low, 4)}}, ${{signed(s.ci_95_high, 4)}}] &middot; <span class="badge ${{s.significant_95 ? "badge-ok" : "badge-warn"}}">${{s.significant_95 ? "significant" : "n.s."}}</span></div>
    </div>`;
  }}).join("");
}}

let catMode = "tuned";
function renderCategoryChart() {{
  document.getElementById("cat-mode-tabs").innerHTML = [
    ["tuned", "Validation-tuned thresholds"],
    ["default", "Default 0.50 threshold"],
  ].map(([k, lbl]) => `<button class="tab-btn ${{k === catMode ? "active" : ""}}" data-mode="${{k}}">${{lbl}}</button>`).join("");
  document.querySelectorAll("#cat-mode-tabs .tab-btn").forEach(btn => {{
    btn.onclick = () => {{ catMode = btn.dataset.mode; renderCategoryChart(); }};
  }});

  const cat = R.targets.category;
  const key = catMode === "tuned" ? "per_label_f1" : "per_label_f1_default";
  const sortedLabels = [...cat.labels].sort((a, b) => cat.families.transformer[key][b] - cat.families.transformer[key][a]);
  document.getElementById("cat-chart").innerHTML = sortedLabels.map(lbl => {{
    const vT = cat.families.tfidf[key][lbl];
    const vE = cat.families.embeddings[key][lbl];
    const vD = cat.families.transformer[key][lbl];
    return `<div class="bar-row">
      <div class="bar-label">${{lbl}}</div>
      <div class="bar-group">
        <div class="bar-track"><div class="bar-bg"><div class="bar-fill" style="width:${{(vT*100).toFixed(1)}}%;background:var(--tfidf)"></div></div><div class="bar-val">${{num(vT)}}</div></div>
        <div class="bar-track"><div class="bar-bg"><div class="bar-fill" style="width:${{(vE*100).toFixed(1)}}%;background:var(--embed)"></div></div><div class="bar-val">${{num(vE)}}</div></div>
        <div class="bar-track"><div class="bar-bg"><div class="bar-fill" style="width:${{(vD*100).toFixed(1)}}%;background:var(--distil)"></div></div><div class="bar-val"><b>${{num(vD)}}</b></div></div>
      </div>
    </div>`;
  }}).join("");
}}

function renderEfficiency() {{
  const E = R.efficiency;
  const rows = [
    ["TF-IDF + LogReg", "CPU", E.tfidf.cpu, E.tfidf.artifact_disk_mb + " MB", E.tfidf.memory.rss_delta_mb + " / " + E.tfidf.memory.rss_peak_mb + " MB"],
    ["MiniLM-L12-v2", "CPU", E.embeddings.cpu, E.embeddings.artifact_disk_mb + " MB*", E.embeddings.memory.rss_delta_mb + " / " + E.embeddings.memory.rss_peak_mb + " MB"],
    ["MiniLM-L12-v2", "CUDA (bf16)", E.embeddings.cuda, E.embeddings.artifact_disk_mb + " MB*", "Shared GPU"],
    ["DistilBERT v2", "CPU", E.transformer.cpu, E.transformer.artifact_disk_mb + " MB", E.transformer.memory.rss_delta_mb + "† / " + E.transformer.memory.rss_peak_mb + " MB"],
    ["DistilBERT v2", "CUDA (bf16)", E.transformer.cuda, E.transformer.artifact_disk_mb + " MB", "Shared GPU"],
  ];
  const body = rows.map(([fam, dev, stats, disk, mem]) => `<tr>
    <td><b>${{fam}}</b></td>
    <td>${{dev}}</td>
    <td>${{num(stats.single_ticket_e2e.p50_ms, 2)}} ms</td>
    <td>${{num(stats.single_ticket_e2e.p95_ms, 2)}} ms</td>
    <td>${{Number(stats.batch32_e2e_throughput_tps).toLocaleString()}} /s</td>
    <td>${{disk}}</td>
    <td>${{mem}}</td>
  </tr>`).join("");
  document.getElementById("eff-table").innerHTML = `<table>
    <thead><tr><th>Family</th><th>Device</th><th>Single p50</th><th>Single p95</th><th>Batch-32 Tput</th><th>Disk Size</th><th>RSS &Delta; / Peak</th></tr></thead>
    <tbody>${{body}}</tbody>
  </table>`;
}}

function renderMLOps() {{
  const mlopsItems = [
    ["Data Validation", "Checks schema, null/blank rate, exact duplicate rate, min class support, and imbalance ratio before training."],
    ["Drift Monitoring (PSI & JSD)", "Reference profile built from 2,000 v2 train rows. Tracks text-length PSI, OOV rate, confidence PSI, and priority JSD."],
    ["Versioned releases", "Validation-gated serving bundles, optional MLflow alias verification, restart-based rollback."],
    ["Confidence Review Queue", "Routes low-confidence tickets to SQLite review queue; stores human label corrections and exports retraining rows."],
    ["Duplicate Detection", "TF-IDF sparse cosine similarity index (5,000 v2 train rows) exposed via POST /similar with configurable threshold."],
    ["Observability & CI", "Prometheus /metrics exposition, 9 MLflow benchmark runs, deterministic CI fixtures, ruff lint, and automated tests."],
  ];
  document.getElementById("mlops-grid").innerHTML = mlopsItems.map(([t, d]) =>
    `<div class="mlops-card"><strong>${{t}}</strong>${{d}}</div>`
  ).join("");

  const models = (REG && REG.models) ? REG.models : {{}};
  const regRows = Object.entries(models).map(([name, entry]) => {{
    const champ = entry.champion;
    const info = entry.versions && entry.versions[champ] ? entry.versions[champ] : {{}};
    return `<tr>
      <td><b>${{name}}</b></td>
      <td><span class="badge badge-ok">${{champ || "—"}}</span></td>
      <td>${{info.backend || "—"}}</td>
      <td class="mono">${{(info.split_sha256 || "").slice(0, 16)}}&hellip;</td>
      <td>${{entry.previous_champion || "none"}}</td>
    </tr>`;
  }}).join("");
  document.getElementById("registry-table").innerHTML = regRows
    ? `<table><thead><tr><th>Target</th><th>Champion</th><th>Backend</th><th>Split SHA-256</th><th>Previous</th></tr></thead><tbody>${{regRows}}</tbody></table>`
    : `<p style="color:var(--muted);font-size:13px;">No registry manifest loaded.</p>`;
}}

renderKPIs();
renderSplits();
renderTaskSection();
renderCategoryChart();
renderEfficiency();
renderMLOps();
document.getElementById("report-footer").textContent =
  `Generated from reports/v2-benchmark/benchmark_results.json · ${{R.generated_at.slice(0, 19).replace("T", " ")}} UTC · ${{R.hardware.device_name}} · PyTorch ${{R.hardware.torch_version}}`;
</script>
</body>
</html>
"""


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    registry = (
        json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        if REGISTRY_PATH.exists()
        else None
    )
    html = build_html(results, manifest, registry)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html, encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
