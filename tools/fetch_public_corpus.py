#!/usr/bin/env python3
"""Assemble a clean, reproducible, 100% public 12-theme corpus (~25M tokens) for NanoBranch packs.

Strictly ZERO private/local files, APC caches, or personal repositories are read.
All sources are either permissively licensed public OSS GitHub codeload tarballs,
CPython stdlib (PSF), public-domain Project Gutenberg texts, Wikipedia CC-BY-SA extracts,
or deterministic procedural generators covering structured SQL/Ops, JSON, LaTeX, tables,
and reasoning traces.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

OUT_DIR = Path.home() / ".cache" / "nanobranch" / "public_corpus"
UA = "nanobranch-corpus-builder/0.2 (Apache-2.0 open-source research)"

THINK_OPEN_PH = "<|NB_THINK_OPEN|>"
THINK_CLOSE_PH = "<|NB_THINK_CLOSE|>"

# Default per-domain character budgets (sum = 103.5M chars ~= 25M tokens across 4 tokenizers)
DEFAULT_DOMAIN_WEIGHTS: dict[int, float] = {
    0: 9.0,   # CODE_PY
    1: 9.0,   # CODE_C_SYS
    2: 8.5,   # CODE_WEB
    3: 8.5,   # SHELL_SQL_OPS
    4: 8.5,   # JSON_TOOL
    5: 8.5,   # MATH_LATEX
    6: 8.0,   # QUANT_FIN
    7: 9.0,   # MD_TECH_DOC
    8: 8.5,   # THINK_REASON
    9: 9.0,   # PROSE_EXPOS
    10: 8.5,  # PROSE_CREATIVE
    11: 8.5,  # MULTILINGUAL_DATA
}

# GitHub codeload tarballs: (org, repo, branch, license, primary_domain_or_None)
OSS_TARBALLS: list[tuple[str, str, str, str, int | None]] = [
    # Python (Domain 0)
    ("pallets", "flask", "main", "BSD-3-Clause", 0),
    ("psf", "requests", "main", "Apache-2.0", 0),
    ("fastapi", "fastapi", "master", "MIT", 0),
    ("pydantic", "pydantic", "main", "MIT", 0),
    ("pytest-dev", "pytest", "main", "MIT", 0),
    ("encode", "httpx", "master", "BSD-3-Clause", 0),
    ("Textualize", "rich", "main", "MIT", 0),
    # C / C++ / Metal / Zig / Rust (Domain 1)
    ("ggml-org", "llama.cpp", "master", "MIT", 1),
    ("ml-explore", "mlx", "main", "MIT", 1),
    ("ashhart", "TensorFold", "main", "Apache-2.0", 1),
    ("libuv", "libuv", "v1.x", "MIT", 1),
    ("BurntSushi", "ripgrep", "master", "MIT", 1),
    ("tokio-rs", "tokio", "master", "MIT", 1),
    # Web / TS / JS / CSS (Domain 2)
    ("vitejs", "vite", "main", "MIT", 2),
    ("preactjs", "preact", "main", "MIT", 2),
    ("sveltejs", "svelte", "main", "MIT", 2),
    ("honojs", "hono", "main", "MIT", 2),
    ("colinhacks", "zod", "main", "MIT", 2),
    # SQL / Ops / Schemas / Math / Docs
    ("sqlfluff", "sqlfluff", "main", "MIT", 3),
    ("OAI", "OpenAPI-Specification", "main", "Apache-2.0", 4),
    ("KaTeX", "KaTeX", "main", "MIT", 5),
    ("Blaizzy", "mlx-vlm", "main", "MIT", 7),
    ("ml-explore", "mlx-lm", "main", "MIT", 7),
]

GUTENBERG_EXPOS: list[tuple[int, str]] = [
    (1228, "Origin of Species (PD)"),
    (3300, "Wealth of Nations (PD)"),
    (1404, "The Federalist Papers (PD)"),
    (815, "Democracy in America (PD)"),
    (2300, "Descent of Man (PD)"),
    (20417, "History of the Peloponnesian War (PD)"),
    (9662, "An Enquiry Concerning Human Understanding (PD)"),
    (16643, "Essays of Ralph Waldo Emerson (PD)"),
    (132, "The Art of War (PD)"),
    (1705, "Discourse on Method (PD)"),
]

GUTENBERG_CREATIVE: list[tuple[int, str]] = [
    (1342, "Pride and Prejudice (PD)"),
    (84, "Frankenstein (PD)"),
    (2701, "Moby-Dick (PD)"),
    (1661, "Adventures of Sherlock Holmes (PD)"),
    (1260, "Jane Eyre (PD)"),
    (1400, "Great Expectations (PD)"),
    (1184, "Count of Monte Cristo (PD)"),
    (2600, "War and Peace (PD)"),
    (2554, "Crime and Punishment (PD)"),
    (28054, "Brothers Karamazov (PD)"),
    (345, "Dracula (PD)"),
    (174, "Picture of Dorian Gray (PD)"),
]

GUTENBERG_MULTI: list[tuple[str, int, str]] = [
    ("fr", 17489, "Les Miserables t1 (FR PD)"),
    ("fr", 17989, "Le Comte de Monte-Cristo t1 (FR PD)"),
    ("fr", 799, "Le Tour du monde en 80 jours (FR PD)"),
    ("de", 22367, "Die Verwandlung (DE PD)"),
    ("de", 2229, "Faust I (DE PD)"),
    ("de", 7205, "Also sprach Zarathustra (DE PD)"),
    ("de", 2407, "Buddenbrooks / DE Classic (DE PD)"),
    ("es", 2000, "Don Quijote (ES PD)"),
    ("es", 15532, "La Celestina (ES PD)"),
    ("it", 1012, "La Divina Commedia (IT PD)"),
    ("it", 45334, "I Promessi Sposi (IT PD)"),
    ("pt", 55752, "Dom Casmurro (PT PD)"),
    ("zh", 23950, "Romance of Three Kingdoms (ZH PD)"),
    ("zh", 23962, "Journey to the West (ZH PD)"),
    ("zh", 24264, "Dream of the Red Chamber (ZH PD)"),
]

WIKI_EN_TITLES = [
    "Branch_predictor", "Speculative_execution", "Reorder_buffer", "Trie",
    "Directed_acyclic_graph", "Byte_pair_encoding", "Transformer_(deep_learning_architecture)",
    "Attention_(machine_learning)", "Mixture_of_experts", "Memory_bandwidth",
    "Cache_hierarchy", "CPU_cache", "Markov_chain", "Rejection_sampling",
    "Dynamic_programming", "Semiconductor_device_fabrication", "Distributed_computing",
    "Floating-point_arithmetic", "Compiler", "Operating_system",
    "Cryptographic_hash_function", "Cyclic_redundancy_check", "Linear_algebra",
    "Eigenvalues_and_eigenvectors", "Bayesian_inference", "Information_theory",
    "Entropy_(information_theory)", "Arithmetic_coding", "Probability_distribution",
    "Graphics_processing_unit",
]

WIKI_MULTI_TITLES = [
    ("zh", "机器学习"), ("zh", "注意力机制"), ("zh", "分支预测"), ("zh", "有向无环图"),
    ("ja", "機械学習"), ("ja", "分岐予測器"), ("ja", "トランスフォーマー_(機械学習モデル)"),
    ("ko", "기계_학습"), ("ko", "분기_예측"),
    ("fr", "Apprentissage_automatique"), ("fr", "Prédiction_de_branchement"),
    ("de", "Maschinelles_Lernen"), ("de", "Sprungvorhersage"),
    ("es", "Aprendizaje_automático"), ("es", "Predictor_de_salto"),
    ("it", "Apprendimento_automatico"), ("pt", "Aprendizado_de_máquina"),
    ("ru", "Машинное_обучение"), ("ar", "تعلم_الآلة"),
]

_SKIP_PARTS = (
    "/node_modules/", "/.git/", "/vendor/", "/third_party/", "/dist/", "/build/",
    "/__pycache__/", "/.pytest_cache/", "/site-packages/", "/migrations/",
    "/benchmarks/fixtures/", "/golden/",
)
_SKIP_NAMES = (
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "cargo.lock",
    "poetry.lock", "uv.lock", ".min.js", ".min.css", ".map",
)
_EXT_PY = (".py",)
_EXT_C_SYS = (".c", ".h", ".cpp", ".hpp", ".cc", ".hh", ".metal", ".zig", ".rs")
_EXT_WEB = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".css", ".svelte")
_EXT_OPS = (".sh", ".bash", ".sql", ".yml", ".yaml", ".toml")
_NAMES_OPS = ("cmakelists.txt", "dockerfile", "makefile")
_EXT_JSON = (".json",)
_EXT_TEX = (".tex", ".sty", ".bib")
_EXT_DOC = (".md", ".rst")
_RE_MD_TABLE = re.compile(r"(?:^\|.*\|\s*\n){3,}", re.MULTILINE)
_RE_I18N_PATH = re.compile(r"/(i18n|locales?|lang|translations?)/", re.IGNORECASE)
_RE_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def _http_get_bytes(url: str, timeout: int = 45, max_bytes: int = 80_000_000) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        chunks: list[bytes] = []
        total = 0
        while True:
            b = resp.read(262_144)
            if not b:
                break
            chunks.append(b)
            total += len(b)
            if total >= max_bytes:
                break
    return b"".join(chunks)


def _strip_gutenberg(txt: str) -> str:
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    start = txt.find("*** START OF")
    if start >= 0:
        nl = txt.find("\n", start)
        if nl >= 0:
            txt = txt[nl + 1 :]
    end = txt.find("*** END OF")
    if end >= 0:
        txt = txt[:end]
    return txt.strip()


def _split_paragraphs(text: str, chunk_chars: int = 16_000, max_chunks: int = 90) -> list[str]:
    paras = [p.strip() for p in re.split(r"(?:\r?\n){2,}", text) if p.strip()]
    out: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for p in paras:
        if cur and cur_len + len(p) + 2 > chunk_chars:
            joined = "\n\n".join(cur)
            if len(joined) >= 600:
                out.append(joined)
                if len(out) >= max_chunks:
                    break
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur and len(out) < max_chunks:
        joined = "\n\n".join(cur)
        if len(joined) >= 600:
            out.append(joined)
    return out


def _looks_text(raw: bytes) -> bool:
    if b"\x00" in raw[:4096]:
        return False
    return True


def _harvest_tarball(spec: tuple[str, str, str, str, int | None]) -> tuple[str, dict[int, list[str]], str | None]:
    org, repo, branch, lic, primary = spec
    label = f"{org}/{repo}@{branch} ({lic})"
    url = f"https://codeload.github.com/{org}/{repo}/tar.gz/refs/heads/{branch}"
    harvested: dict[int, list[str]] = {e: [] for e in (0, 1, 2, 3, 4, 5, 6, 7, 11)}
    per_dom_cap = {
        0: 2_200_000, 1: 2_400_000, 2: 2_400_000,
        3: 1_800_000, 4: 1_600_000, 5: 1_800_000,
        6: 800_000, 7: 1_800_000, 11: 600_000,
    }
    dom_bytes = {k: 0 for k in per_dom_cap}
    try:
        data = _http_get_bytes(url, timeout=60, max_bytes=90_000_000)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                sz = member.size
                if sz < 300 or sz > 150_000:
                    continue
                low = "/" + member.name.lower()
                if any(sp in low for sp in _SKIP_PARTS):
                    continue
                base = low.rsplit("/", 1)[-1]
                if any(base.endswith(sn) for sn in _SKIP_NAMES):
                    continue

                target_dom: int | None = None
                is_i18n = bool(_RE_I18N_PATH.search(low))
                if base.endswith(_EXT_PY):
                    target_dom = 0
                elif base.endswith(_EXT_C_SYS):
                    target_dom = 1
                elif base.endswith(_EXT_WEB):
                    target_dom = 2
                elif base.endswith(_EXT_OPS) or base in _NAMES_OPS:
                    target_dom = 3
                elif base.endswith(_EXT_JSON):
                    target_dom = 4
                elif base.endswith(_EXT_TEX):
                    target_dom = 5
                elif base.endswith(_EXT_DOC):
                    target_dom = 7
                if target_dom is None:
                    continue
                if dom_bytes[target_dom] >= per_dom_cap[target_dom] and not (target_dom == 7 and dom_bytes[6] < per_dom_cap[6]):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw = fobj.read(150_000)
                if not _looks_text(raw):
                    continue
                try:
                    txt = raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                # Skip ultra-long minified lines
                if max((len(ln) for ln in txt.splitlines()[:40]), default=0) > 1200:
                    continue
                if is_i18n and dom_bytes[11] < per_dom_cap[11] and len(_RE_NON_ASCII.findall(txt)) >= 40:
                    harvested[11].append(txt)
                    dom_bytes[11] += len(txt)
                if target_dom == 7 and dom_bytes[6] < per_dom_cap[6]:
                    tables = _RE_MD_TABLE.findall(txt)
                    if tables:
                        joined_tbl = "\n\n".join(tables)
                        if len(joined_tbl) >= 250:
                            harvested[6].append(joined_tbl)
                            dom_bytes[6] += len(joined_tbl)
                if dom_bytes[target_dom] < per_dom_cap[target_dom]:
                    harvested[target_dom].append(txt)
                    dom_bytes[target_dom] += len(txt)
        return label, harvested, None
    except Exception as exc:
        return label, harvested, str(exc)


def _fetch_gutenberg_book(gid: int, label: str, max_chars: int = 1_400_000) -> tuple[str, list[str], str | None]:
    url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
    try:
        raw = _http_get_bytes(url, timeout=30, max_bytes=2_500_000)
        txt = _strip_gutenberg(raw.decode("utf-8", errors="ignore"))[:max_chars]
        chunks = _split_paragraphs(txt, chunk_chars=16_000, max_chunks=90)
        return f"gutenberg#{gid}:{label}", chunks, None
    except Exception as exc:
        return f"gutenberg#{gid}:{label}", [], str(exc)


def _fetch_wiki_extract(lang: str, title: str) -> str:
    enc = urllib.parse.quote(title, safe="")
    url = (
        f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts"
        f"&explaintext=1&format=json&titles={enc}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    pages = data.get("query", {}).get("pages", {})
    for p in pages.values():
        ext = p.get("extract", "")
        if ext:
            return ext
    return ""


def _collect_python_stdlib(max_chars: int = 4_000_000) -> list[str]:
    lib_dir = Path(sys.base_prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    out: list[str] = []
    total = 0
    if not lib_dir.is_dir():
        return out
    skip = ("site-packages", "/test/", "/tests/", "idle_test", "__pycache__", "/turtledemo/")
    for p in sorted(lib_dir.rglob("*.py")):
        ps = str(p)
        if any(s in ps for s in skip):
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if 350 <= len(txt) <= 120_000:
            out.append(txt)
            total += len(txt)
            if total >= max_chars:
                break
    return out


# ---------------------------------------------------------------------------
# Diverse deterministic procedural generators for structured domains
# ---------------------------------------------------------------------------

def _gen_shell_sql_ops_to_target(rng: random.Random, target_chars: int) -> list[str]:
    svcs = [
        "api-gateway", "inference-worker", "metrics-collector", "cache-proxy", "scheduler",
        "indexer", "auth-service", "billing-api", "ingest-pipeline", "search-ranker",
        "stream-router", "batch-exporter", "feature-store", "registry-sync", "edge-tls",
    ]
    tables = [
        "requests", "telemetry_events", "deployments", "model_runs", "benchmark_results",
        "cache_stats", "sessions", "invoices", "audit_logs", "node_metrics", "queue_depth",
    ]
    cols = [
        "created_at", "service_name", "region", "status_code", "latency_ms",
        "tokens_per_sec", "memory_gb", "tenant_id", "pod_name", "exit_code", "cache_hit",
    ]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1", "eu-west-1"]
    docs: list[str] = []
    cur = 0
    d = 0
    while cur < target_chars:
        kind = d % 8
        svc = rng.choice(svcs)
        ns = rng.choice(["default", "prod", "staging", "ml-serving", "observability"])
        tbl = rng.choice(tables)
        c1, c2, c3 = rng.sample(cols, 3)
        reg = rng.choice(regions)
        tag = f"v{rng.randint(1, 12)}.{rng.randint(0, 24)}.{rng.randint(0, 45)}"
        port = rng.choice([3000, 5432, 6379, 8000, 8080, 9090, 9100])
        if kind == 0:
            txt = (
                f"#!/usr/bin/env bash\nset -euo pipefail\n\n"
                f"NAMESPACE=\"{ns}\"\nSERVICE=\"{svc}\"\nIMAGE_TAG=\"{tag}\"\nREGION=\"{reg}\"\n"
                f"kubectl -n \"${{NAMESPACE}}\" rollout status \"deployment/${{SERVICE}}\" --timeout=180s\n"
                f"kubectl -n \"${{NAMESPACE}}\" get pods -l \"app=${{SERVICE}}\" -o wide\n"
                f"curl -sf \"http://127.0.0.1:{port}/healthz\" | jq -r '.status'\n"
            )
        elif kind == 1:
            txt = (
                f"-- Analytical aggregation for {svc} ({reg})\n"
                f"WITH filtered AS (\n"
                f"  SELECT {c1}, {c2}, {c3}, latency_ms\n"
                f"  FROM {tbl}\n"
                f"  WHERE service_name = '{svc}'\n"
                f"    AND region = '{reg}'\n"
                f"    AND created_at >= NOW() - INTERVAL '{rng.randint(1, 72)} hours'\n"
                f")\n"
                f"SELECT {c1}, {c2},\n"
                f"       COUNT(*) AS total_rows,\n"
                f"       ROUND(AVG(latency_ms), 2) AS avg_ms,\n"
                f"       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms\n"
                f"FROM filtered\n"
                f"GROUP BY {c1}, {c2}\n"
                f"HAVING COUNT(*) >= {rng.choice([5, 10, 50, 100])}\n"
                f"ORDER BY p95_ms DESC\nLIMIT {rng.choice([10, 25, 50, 100])};\n"
            )
        elif kind == 2:
            txt = (
                f"apiVersion: apps/v1\nkind: Deployment\nmetadata:\n"
                f"  name: {svc}\n  namespace: {ns}\n  labels:\n    app: {svc}\n    tier: backend\n"
                f"spec:\n  replicas: {rng.randint(2, 12)}\n"
                f"  selector:\n    matchLabels:\n      app: {svc}\n"
                f"  template:\n    metadata:\n      labels:\n        app: {svc}\n"
                f"    spec:\n      containers:\n        - name: {svc}\n"
                f"          image: ghcr.io/example/{svc}:{tag}\n"
                f"          ports:\n            - containerPort: {port}\n"
                f"          resources:\n            requests:\n              cpu: \"{rng.choice([250, 500, 1000])}m\"\n"
                f"              memory: \"{rng.choice([512, 1024, 2048])}Mi\"\n"
            )
        elif kind == 3:
            txt = (
                f"[Unit]\nDescription={svc} service ({reg})\nAfter=network-online.target\nWants=network-online.target\n\n"
                f"[Service]\nType=simple\nUser=svcuser\nWorkingDirectory=/opt/{svc}\n"
                f"ExecStart=/opt/{svc}/bin/{svc} --port {port} --region {reg} --workers {rng.randint(2, 16)}\n"
                f"Restart=always\nRestartSec={rng.randint(2, 10)}\nLimitNOFILE=65536\n\n"
                f"[Install]\nWantedBy=multi-user.target\n"
            )
        elif kind == 4:
            txt = (
                f"name: ci-{svc}\non:\n  push:\n    branches: [main]\n  pull_request:\n\n"
                f"jobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n"
                f"      - uses: actions/checkout@v4\n"
                f"      - name: Build {svc} {tag}\n"
                f"        run: |\n          cmake -S . -B build -DCMAKE_BUILD_TYPE=Release\n"
                f"          cmake --build build --parallel\n"
                f"          ctest --test-dir build --output-on-failure\n"
            )
        elif kind == 5:
            txt = (
                f"CREATE TABLE IF NOT EXISTS {tbl}_{d % 50} (\n"
                f"  id BIGSERIAL PRIMARY KEY,\n"
                f"  tenant_id UUID NOT NULL,\n"
                f"  service_name TEXT NOT NULL DEFAULT '{svc}',\n"
                f"  region TEXT NOT NULL CHECK (region IN ('us-east-1', 'us-west-2', 'eu-central-1')),\n"
                f"  status_code INTEGER NOT NULL,\n"
                f"  latency_ms DOUBLE PRECISION NOT NULL,\n"
                f"  payload JSONB NOT NULL DEFAULT '{{}}'::jsonb,\n"
                f"  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()\n);\n"
                f"CREATE INDEX IF NOT EXISTS idx_{tbl}_{c1}_{d % 50} ON {tbl}_{d % 50} ({c1}, created_at DESC);\n"
            )
        elif kind == 6:
            txt = (
                f"-- DuckDB Parquet scan & rollup for run {d}\n"
                f"COPY (\n"
                f"  SELECT date_trunc('hour', created_at) AS hr,\n"
                f"         service_name,\n"
                f"         COUNT(*) AS n_req,\n"
                f"         quantile_cont(latency_ms, 0.50) AS p50_ms,\n"
                f"         quantile_cont(latency_ms, 0.99) AS p99_ms\n"
                f"  FROM read_parquet('s3://telemetry/{reg}/{tbl}/*.parquet')\n"
                f"  WHERE status_code < 500\n"
                f"  GROUP BY 1, 2\n"
                f") TO '/tmp/rollup_{d % 20}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);\n"
            )
        else:
            txt = (
                f"#!/usr/bin/env bash\n# Rotate & verify backup for {svc}\nset -euo pipefail\n"
                f"SRC=\"/var/lib/{svc}/data\"\nDST=\"/var/backups/{svc}/{tag}\"\n"
                f"mkdir -p \"${{DST}}\"\n"
                f"rsync -a --delete \"${{SRC}}/\" \"${{DST}}/\"\n"
                f"find \"/var/backups/{svc}\" -maxdepth 1 -type d -mtime +{rng.randint(7, 30)} -exec rm -rf {{}} +\n"
                f"sha256sum \"${{DST}}\"/manifest.json | tee \"${{DST}}/manifest.sha256\"\n"
            )
        docs.append(txt)
        cur += len(txt)
        d += 1
    return docs


def _gen_json_tools_to_target(rng: random.Random, target_chars: int) -> list[str]:
    tools = [
        "read_file", "write_file", "edit_file", "run_command", "search_web",
        "query_sql", "deploy_service", "inspect_cluster", "fetch_metrics",
        "list_objects", "create_ticket", "update_schema", "run_benchmark",
        "get_diff", "summarize_logs", "check_health",
    ]
    envs = ["prod", "staging", "dev", "canary", "us-east-1", "eu-central-1", "ap-northeast-1"]
    statuses = ["pending", "running", "succeeded", "failed", "queued", "verified", "cancelled"]
    docs: list[str] = []
    cur = 0
    d = 0
    while cur < target_chars:
        kind = d % 8
        tool = rng.choice(tools)
        env = rng.choice(envs)
        st = rng.choice(statuses)
        lat = round(rng.uniform(0.3, 420.0), 2)
        if kind == 0:
            items = []
            for k in range(rng.randint(3, 6)):
                l2 = round(rng.uniform(0.4, 240.0), 2)
                items.append({
                    "id": f"call_{d}_{k}",
                    "type": "function",
                    "function": {
                        "name": rng.choice(tools),
                        "arguments": {
                            "target": f"svc_{rng.randint(1, 120)}",
                            "environment": rng.choice(envs),
                            "timeout_ms": rng.choice([500, 1000, 5000, 15000]),
                            "retry": rng.choice([True, False]),
                        },
                    },
                    "metrics": {"p50_ms": round(l2 * 0.85, 2), "p95_ms": round(l2 * 1.45, 2)},
                })
            obj = {"request_id": f"req_{d:06d}", "status": "ok", "tool_calls": items}
        elif kind == 1:
            obj = {
                "jsonrpc": "2.0",
                "id": d,
                "result": {
                    "content": [{"type": "text", "text": f"Matched {rng.randint(1, 80)} rows in {env}"}],
                    "isError": rng.random() < 0.08,
                    "structuredContent": {"tool": tool, "latency_ms": lat, "rows": rng.randint(0, 500)},
                },
            }
        elif kind == 2:
            obj = {
                "data": [
                    {"id": f"item_{d}_{i}", "status": rng.choice(statuses), "score": round(rng.random(), 4), "region": rng.choice(envs)}
                    for i in range(rng.randint(4, 8))
                ],
                "pagination": {"page": (d % 12) + 1, "page_size": 25, "next_cursor": f"cur_{d * 31:x}", "has_more": rng.choice([True, False])},
            }
        elif kind == 3:
            obj = {
                "openapi": "3.1.0",
                "info": {"title": f"Service API {d % 40}", "version": f"1.{d % 9}.0"},
                "paths": {
                    f"/v1/{tool}": {
                        "post": {
                            "operationId": f"{tool}_{d % 10}",
                            "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object"}}}},
                            "responses": {"200": {"description": "OK"}, "422": {"description": "Validation error"}},
                        }
                    }
                },
            }
        elif kind == 4:
            obj = {
                "id": f"chatcmpl-{d:08x}",
                "object": "chat.completion.chunk",
                "model": rng.choice(["qwen-3.8", "glm-5.3", "deepseek-v4.1", "mistral-5"]),
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": f"Step {d % 7} verified."}, "finish_reason": None}],
                "usage": {"prompt_tokens": rng.randint(128, 32768), "completion_tokens": rng.randint(16, 2048)},
            }
        elif kind == 5:
            obj = {
                "error": {
                    "code": rng.choice(["INVALID_ARGUMENT", "TIMEOUT", "RATE_LIMITED", "NOT_FOUND", "CONFLICT"]),
                    "message": f"Operation {tool} failed in {env} after {lat}ms",
                    "retryable": rng.choice([True, False]),
                    "trace_id": f"{rng.getrandbits(64):016x}",
                    "details": [{"field": "target", "reason": "constraint_violation"}],
                }
            }
        elif kind == 6:
            obj = {
                "entity": f"doc_{d:06d}",
                "language": rng.choice(["en", "fr", "de", "es", "ja", "zh"]),
                "classification": {"label": rng.choice(["code", "prose", "math", "sql", "json"]), "confidence": round(rng.uniform(0.6, 0.99), 3)},
                "extracted_fields": {"author": f"contributor_{d % 80}", "year": rng.randint(2015, 2026), "license": rng.choice(["Apache-2.0", "MIT", "BSD-3-Clause"])},
            }
        else:
            obj = {
                "ts_ms": 1760000000000 + d * 1000,
                "service": f"worker-{rng.randint(1, 32)}",
                "env": env,
                "level": rng.choice(["INFO", "WARN", "ERROR"]),
                "event": st,
                "metrics": {
                    "cpu_pct": round(rng.uniform(5.0, 95.0), 1),
                    "mem_mib": rng.randint(256, 32768),
                    "queue_len": rng.randint(0, 64),
                    "draft_acc_pct": round(rng.uniform(52.0, 94.0), 1),
                },
            }
        txt = json.dumps(obj, indent=2)
        docs.append(txt)
        cur += len(txt)
        d += 1
    return docs


def _gen_math_latex_to_target(rng: random.Random, target_chars: int) -> list[str]:
    docs: list[str] = []
    cur = 0
    d = 0
    while cur < target_chars:
        a, b, c = rng.randint(2, 11), rng.randint(1, 9), rng.randint(2, 7)
        n, k = rng.randint(4, 24), rng.randint(2, 8)
        kind = d % 12
        if kind == 0:
            txt = (
                f"\\section{{Linear Algebra Problem {d}}}\n"
                f"Let $A \\in \\mathbb{{R}}^{{{n} \\times {n}}}$ be symmetric positive definite with eigenvalues "
                f"$\\lambda_1 \\ge \\dots \\ge \\lambda_{{{n}}} > 0$. Then $\\|A\\|_2 = \\lambda_1$ and "
                f"$\\kappa(A) = \\lambda_1 / \\lambda_{{{n}}}$. By the spectral theorem, "
                f"$A = Q \\Lambda Q^\\top$ where $Q^\\top Q = I_{{{n}}}$. For any $x \\neq 0$,\n"
                f"\\[\n  \\lambda_{{{n}}} \\le \\frac{{x^\\top A x}}{{x^\\top x}} \\le \\lambda_1.\n\\]\n"
            )
        elif kind == 1:
            txt = (
                f"\\section{{Calculus Identity {d}}}\n"
                f"Evaluate the definite integral via integration by parts:\n"
                f"\\[\n  I = \\int_0^{{{a}}} x^{{{k}}} e^{{-{b} x}} \\, dx = "
                f"\\left[-\\frac{{x^{{{k}}}}}{{{b}}} e^{{-{b}x}}\\right]_0^{{{a}}} + "
                f"\\frac{{{k}}}{{{b}}} \\int_0^{{{a}}} x^{{{k-1}}} e^{{-{b} x}} \\, dx.\n\\]\n"
            )
        elif kind == 2:
            txt = (
                f"\\section{{Probability & Rejection Sampling {d}}}\n"
                f"Given target distribution $P(x)$ over $\\mathcal{{V}}$ and candidate $d$, set $\\alpha = P(d)$ "
                f"and residual $P_{{\\mathrm{{res}}}}(x) = P(x)/(1-\\alpha)$ for $x \\neq d$. "
                f"Then $\\Pr[Y = x] = \\alpha \\cdot \\mathbb{{I}}[x = d] + (1 - \\alpha) P_{{\\mathrm{{res}}}}(x) = P(x)$.\n"
            )
        elif kind == 3:
            txt = (
                f"\\section{{Information Theory {d}}}\n"
                f"For discrete random variables $X, Y$, the Shannon entropy satisfies $H(X) = -\\sum_x p(x) \\log_2 p(x)$, "
                f"and mutual information $I(X; Y) = H(X) - H(X \\mid Y) = D_{{\\mathrm{{KL}}}}(p_{{X,Y}} \\| p_X p_Y) \\ge 0$. "
                f"By Gibbs' inequality, equality holds if and only if $X \\perp Y$.\n"
            )
        elif kind == 4:
            txt = (
                f"\\section{{Convex Optimization {d}}}\n"
                f"Consider minimizing $f(x) = \\frac{{1}}{{2}} \\|Ax - y\\|_2^2 + \\frac{{{b}}}{{2}} \\|x\\|_2^2$. "
                f"The gradient is $\\nabla f(x) = A^\\top (Ax - y) + {b} x$ and Hessian is $H = A^\\top A + {b} I \\succ 0$. "
                f"Gradient descent with step $\\eta \\le 1/L$ converges linearly at rate $(1 - \\mu/L)^t$.\n"
            )
        elif kind == 5:
            txt = (
                f"\\section{{Differential Equations {d}}}\n"
                f"Solve the linear recurrence / ODE $y''(t) + {a} y'(t) + {b} y(t) = {c} e^{{-t}}$. "
                f"The characteristic equation $r^2 + {a}r + {b} = 0$ yields roots "
                f"$r = \\frac{{-{a} \\pm \\sqrt{{{a*a}-{4*b}}}}}{{2}}$.\n"
            )
        elif kind == 6:
            txt = (
                f"\\section{{Graph Theory {d}}}\n"
                f"Let $G = (V, E)$ be a directed acyclic graph with $|V| = {n*10}$ and $|E| = {n*18}$. "
                f"A topological ordering exists iff $G$ contains no directed cycle; Kahn's algorithm computes it in "
                f"$O(|V| + |E|)$ time and space.\n"
            )
        elif kind == 7:
            txt = (
                f"\\section{{Number Theory {d}}}\n"
                f"By Euler's theorem, if $\\gcd({a}, {n}) = 1$ then ${a}^{{\\varphi({n})}} \\equiv 1 \\pmod{{{n}}}$. "
                f"Using the extended Euclidean algorithm we find integers $u, v$ such that ${a}u + {n}v = 1$.\n"
            )
        elif kind == 8:
            txt = (
                f"\\section{{Bayesian Statistics {d}}}\n"
                f"With prior $\\theta \\sim \\mathrm{{Beta}}({a}, {b})$ and binomial likelihood "
                f"$s \\mid \\theta \\sim \\mathrm{{Bin}}({n}, \\theta)$, the posterior is "
                f"$\\theta \\mid s \\sim \\mathrm{{Beta}}({a}+s, {b}+{n}-s)$, with posterior mean "
                f"$\\mathbb{{E}}[\\theta \\mid s] = \\frac{{{a}+s}}{{{a+b+n}}}$.\n"
            )
        elif kind == 9:
            txt = (
                f"\\section{{Attention & Backprop {d}}}\n"
                f"Scaled dot-product attention computes $\\mathrm{{Attn}}(Q, K, V) = \\mathrm{{softmax}}(Q K^\\top / \\sqrt{{d_k}}) V$. "
                f"For $d_k = {a*16}$, the variance of $q^\\top k$ under unit-variance entries is normalized to $1$, "
                f"preventing softmax saturation.\n"
            )
        elif kind == 10:
            txt = (
                f"\\section{{Numerical Methods {d}}}\n"
                f"Newton-Raphson iterates $x_{{t+1}} = x_t - f(x_t) / f'(x_t)$. Near a simple root $x^*$ with $f'(x^*) \\neq 0$, "
                f"error decays quadratically: $|e_{{t+1}}| \\le \\frac{{|f''(\\xi)|}}{{2 |f'(x^*)|}} |e_t|^2$.\n"
            )
        else:
            txt = (
                f"\\section{{Amortized Speculative Cost {d}}}\n"
                f"For draft width $W \\in \\{{1, \\dots, 10\\}}$ and conditional step survival probabilities $p_i$, "
                f"the expected tokens emitted per verify step is $1 + \\sum_{{j=1}}^{{W}} \\prod_{{i=1}}^{{j}} p_i$. "
                f"Expected latency per accepted token is $T(W+1) / (1 + \\sum_{{j=1}}^{{W}} \\prod_{{i=1}}^{{j}} p_i)$.\n"
            )
        docs.append(txt)
        cur += len(txt)
        d += 1
    return docs


def _gen_quant_tables_to_target(rng: random.Random, target_chars: int) -> list[str]:
    configs = ["Baseline", "Candidate-A", "Candidate-B", "Optimized", "Tiered", "Parallel", "Compact", "Reference"]
    docs: list[str] = []
    cur = 0
    d = 0
    while cur < target_chars:
        kind = d % 8
        base_ms = rng.uniform(10.0, 32.0)
        if kind == 0:
            rows = [
                f"### Benchmark Matrix #{d}",
                "| Configuration | Latency (ms) | Throughput (tok/s) | Speedup | Hit Rate | Memory (GiB) | Exact |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
            for cfg in configs[: rng.randint(4, 7)]:
                mult = rng.uniform(0.45, 1.08)
                ms = base_ms * mult
                rows.append(f"| `{cfg}_{d % 50}` | {ms:.2f} | {1000.0/ms:.2f} | {base_ms/ms:.2f}x | {rng.uniform(42, 95):.1f}% | {rng.uniform(18, 104):.2f} | EXACT |")
            txt = "\n".join(rows) + "\n"
        elif kind == 1:
            rows = [
                f"### Scaling Law Summary #{d}",
                "| Corpus Tokens | Portal Hits | S1 Precision | Mean Acc/Hit | Acc/100 tok | Size (MiB) |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
            for toks in ("500K", "2M", "5M", "10M", "25M"):
                rows.append(f"| {toks} | {rng.randint(2, 24):.2f}% | {rng.uniform(72, 95):.1f}% | {rng.uniform(1.1, 2.9):.2f} | {rng.uniform(3.5, 22.0):.2f} | {rng.uniform(5.8, 14.5):.2f} |")
            txt = "\n".join(rows) + "\n"
        elif kind == 2:
            rows = [
                f"### Regression Table #{d}",
                "| Factor | Coef | Std Err | t-Stat | p-Value | R² |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for f in ("MKT-RF", "SMB", "HML", "MOM", "QUALITY", "CARRY"):
                coef = rng.uniform(-0.4, 1.3)
                se = rng.uniform(0.02, 0.18)
                rows.append(f"| {f} | {coef:.4f} | {se:.4f} | {coef/se:.2f} | {rng.uniform(0.001, 0.45):.4f} | {rng.uniform(0.12, 0.88):.3f} |")
            txt = "\n".join(rows) + "\n"
        elif kind == 3:
            rev = rng.uniform(120.0, 950.0)
            cogs = rev * rng.uniform(0.28, 0.55)
            gp = rev - cogs
            opex = rev * rng.uniform(0.18, 0.34)
            txt = (
                f"### Quarterly Summary FY{2022 + (d % 5)} Q{(d % 4) + 1} (Run {d})\n"
                f"| Line Item | Actual ($M) | Prior ($M) | YoY | Margin |\n"
                f"|---|---:|---:|---:|---:|\n"
                f"| Revenue | {rev:.1f} | {rev*0.87:.1f} | +14.9% | 100.0% |\n"
                f"| Cost of Revenue | {cogs:.1f} | {cogs*0.91:.1f} | +9.9% | {100*cogs/rev:.1f}% |\n"
                f"| Gross Profit | {gp:.1f} | {gp*0.84:.1f} | +19.0% | {100*gp/rev:.1f}% |\n"
                f"| Operating Income | {gp-opex:.1f} | {(gp-opex)*0.81:.1f} | +23.5% | {100*(gp-opex)/rev:.1f}% |\n"
            )
        elif kind == 4:
            rows = [
                f"### Risk & Factor Attribution #{d}",
                "| Sleeve | Weight | Return (bps) | Vol (%) | Sharpe | Max DD (%) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for s in ("Core-EQ", "Rates", "Credit", "Vol-Arb", "Cash"):
                rows.append(f"| {s} | {rng.uniform(5, 45):.1f}% | {rng.randint(-120, 340)} | {rng.uniform(1.2, 16.5):.2f} | {rng.uniform(-0.3, 2.4):.2f} | {rng.uniform(-18.0, -0.5):.1f} |")
            txt = "\n".join(rows) + "\n"
        elif kind == 5:
            rows = [
                f"### Ablation Matrix #{d}",
                "| Variant | TTFT p50 (s) | TTFT p95 (s) | Decode tok/s | Errors | Δ vs Base |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for v in ("base", "+cache", "+prefetch", "+dag", "+rob", "+all"):
                rows.append(f"| `{v}` | {rng.uniform(0.18, 2.4):.2f} | {rng.uniform(0.35, 6.2):.2f} | {rng.uniform(42, 118):.1f} | 0 | {rng.uniform(-2.0, 48.0):+.1f}% |")
            txt = "\n".join(rows) + "\n"
        elif kind == 6:
            rows = [
                f"### SLA Compliance Report #{d}",
                "| Service | Availability | p50 (ms) | p99 (ms) | Error Budget Left | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
            for sv in ("gateway", "inference", "tts", "stt", "storage"):
                rows.append(f"| {sv} | {rng.uniform(99.5, 99.995):.3f}% | {rng.uniform(4, 48):.1f} | {rng.uniform(25, 290):.1f} | {rng.uniform(12, 98):.1f}% | PASS |")
            txt = "\n".join(rows) + "\n"
        else:
            rows = [
                f"### Memory Capacity Budget #{d}",
                "| Component | Footprint (GiB) | Share (%) | Placement | Evictable |",
                "|---|---:|---:|---|---|",
            ]
            for comp, place, ev in (("Weights", "DRAM", "NO"), ("KV-Cache", "DRAM", "NO"), ("BP-DAG", "L2/SLC", "YES"), ("DAWG", "SLC", "YES"), ("APC-RAM", "DRAM", "YES")):
                fp = rng.uniform(0.01, 88.0)
                rows.append(f"| {comp} | {fp:.2f} | {rng.uniform(0.1, 85.0):.1f}% | {place} | {ev} |")
            txt = "\n".join(rows) + "\n"
        docs.append(txt)
        cur += len(txt)
        d += 1
    return docs


def _gen_think_reason_to_target(rng: random.Random, target_chars: int) -> list[str]:
    docs: list[str] = []
    cur = 0
    d = 0
    while cur < target_chars:
        kind = d % 12
        x, y, z = rng.randint(11, 97), rng.randint(3, 29), rng.randint(2, 17)
        bw = rng.choice([400, 600, 800, 1200, 1600])
        gb = round(rng.uniform(3.2, 14.4), 2)
        floor = round(gb / bw * 1000.0, 2)
        if kind == 0:
            body = (
                f"Let's trace the stack trace in case {d}.\n"
                f"1. The segfault occurred at offset `0x10` during teardown on a background dispatch queue.\n"
                f"2. Wait — why is the pointer invalid? Because the runtime deallocated an object without holding the interpreter lock.\n"
                f"3. Let's check the fix: acquire the lock around the release callback and confirm zero dangling references.\n"
                f"Therefore, wrapping the dealloc path prevents the race condition."
            )
            ans = "Acquire the lock during background teardown so reference count decrements are serialized."
        elif kind == 1:
            body = (
                f"We need to compute ({x} * {y}) + {z}.\n"
                f"First, split {x} * {y} = ({x // 10 * 10} * {y}) + ({x % 10} * {y}) = {(x // 10 * 10) * y} + {(x % 10) * y} = {x * y}.\n"
                f"Next, add {z}: {x * y} + {z} = {x * y + z}.\n"
                f"Double-check modulo 9: ({x % 9} * {y % 9} + {z % 9}) % 9 = {(x * y + z) % 9}. Matches."
            )
            ans = f"The result is **{x * y + z}**."
        elif kind == 2:
            body = (
                f"Let's inspect the SQL query plan for table `events_{d % 20}`.\n"
                f"Step 1: Currently it performs a sequential scan over {x * 10000} rows because the filter column lacks a composite index.\n"
                f"Step 2: Adding `(tenant_id, created_at DESC)` converts the filter to an index-only scan.\n"
                f"Step 3: Check write amplification — one extra B-tree index is negligible compared to read latency savings.\n"
                f"So the composite index is the cleanest fix."
            )
            ans = "Create a composite index on `(tenant_id, created_at DESC)`."
        elif kind == 3:
            body = (
                f"Let's evaluate the memory bandwidth wire floor for run {d}.\n"
                f"Weight read per token = {gb} GB; achievable DRAM bandwidth = {bw} GB/s.\n"
                f"Wire time = {gb} / {bw} * 1000 = {floor} ms/token ({round(1000.0 / max(floor, 0.01), 1)} tok/s ceiling).\n"
                f"Notice: speculative verification amortizes this single read across multiple accepted tokens."
            )
            ans = f"The bandwidth floor is **{floor} ms/token**."
        elif kind == 4:
            body = (
                f"Analyzing time and space complexity for algorithm {d}.\n"
                f"- Outer pass touches $N = {x * 100}$ items once: $O(N)$.\n"
                f"- Inner lookup uses a fixed 4-way set-associative table: $O(1)$ per step.\n"
                f"- Memory is statically bounded by the table size, zero heap growth.\n"
                f"Conclusion: linear time $O(N)$ and constant auxiliary space $O(1)$."
            )
            ans = "Time complexity is $O(N)$ and auxiliary space is $O(1)$."
        elif kind == 5:
            body = (
                f"Code review check #{d}: looking for subtle ownership bugs.\n"
                f"Wait — the function returns a borrowed slice referencing a local stack buffer.\n"
                f"When the function exits, the stack frame is invalidated (use-after-return).\n"
                f"Fix: either write into a caller-supplied slice or allocate from the passed allocator."
            )
            ans = "Avoid returning a slice into a stack-local buffer; write into caller-owned storage instead."
        elif kind == 6:
            body = (
                f"Evaluating constraint satisfaction for variables A, B, C (case {d}).\n"
                f"Given A + B = {x + y}, B > C, and C = {z}. Let's test feasibility: if B = {z + 1}, then A = {x + y - z - 1}.\n"
                f"Wait — check whether A must be positive. Since {x} + {y} > {z + 1}, yes, A > 0 holds.\n"
                f"All constraints are satisfied."
            )
            ans = f"One valid assignment is `A={x + y - z - 1}, B={z + 1}, C={z}`."
        elif kind == 7:
            p_hit = round(rng.uniform(0.6, 0.95), 2)
            p_b = round(rng.uniform(0.1, 0.4), 2)
            num = p_hit * p_b
            den = num + (1.0 - p_hit) * (1.0 - p_b)
            post = round(num / max(den, 1e-6), 3)
            body = (
                f"Bayes update #{d}: prior P(H)={p_b}, likelihood P(E|H)={p_hit}, false positive P(E|~H)={round(1-p_hit, 2)}.\n"
                f"Numerator = {round(num, 4)}. Evidence P(E) = {round(den, 4)}.\n"
                f"Posterior P(H|E) = {post}. Let's verify 0 <= post <= 1: yes."
            )
            ans = f"The posterior probability is **{post}**."
        elif kind == 8:
            body = (
                f"Tracing tokenizer round-trip for snippet {d}.\n"
                f"1. Encode raw UTF-8 bytes into base token IDs.\n"
                f"2. Apply any fixed special-token offset (e.g. +1000 when specials occupy 0..999).\n"
                f"3. Verify decode(encode(s)) == s for ASCII, punctuation, and multibyte CJK.\n"
                f"If any sentinel hash mismatches, refuse to attach the pack."
            )
            ans = "Validate all 16 sentinel hashes before enabling the model pack."
        elif kind == 9:
            body = (
                f"Diagnosing lock contention in concurrent pipeline #{d}.\n"
                f"Wait: Thread A acquires `mu_cache` then `mu_pool`; Thread B acquires `mu_pool` then `mu_cache`.\n"
                f"That is a classic lock-order inversion leading to deadlock under bursty traffic.\n"
                f"Enforce a single global order (`mu_pool` -> `mu_cache`) to eliminate the cycle."
            )
            ans = "Enforce a strict lock ordering (`mu_pool` before `mu_cache`)."
        elif kind == 10:
            body = (
                f"Checking JSON schema validation error #{d}.\n"
                f"The payload sends `timeout_ms` as a string `\"{y}00\"`, but the schema expects `integer` with `minimum: 1`.\n"
                f"Also check whether `retry` defaults to `false` when omitted: yes, it is optional.\n"
                f"Convert `timeout_ms` to an integer and re-validate."
            )
            ans = "Change `timeout_ms` from a string to a positive integer."
        else:
            acc = round(rng.uniform(0.55, 0.90), 2)
            expected = round(1.0 + acc + acc**2 + acc**3, 2)
            body = (
                f"Sanity-checking speculative acceptance gain #{d}.\n"
                f"With constant conditional step accuracy p = {acc} and draft width W = 3:\n"
                f"Expected emitted tokens = 1 + p + p^2 + p^3 = {expected}.\n"
                f"If verify overhead is 1.15x a single decode step, net speedup is {round(expected / 1.15, 2)}x."
            )
            ans = f"Net speedup is approximately **{round(expected / 1.15, 2)}x**."
        txt = f"{THINK_OPEN_PH}\n{body}\n{THINK_CLOSE_PH}\n{ans}"
        docs.append(txt)
        cur += len(txt)
        d += 1
    return docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-chars", type=int, default=103_500_000, help="Total target chars across 12 domains (~25M tokens).")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent HTTP download workers.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261229)

    w_sum = sum(DEFAULT_DOMAIN_WEIGHTS.values())
    targets = {e: int(args.target_chars * (w / w_sum)) for e, w in DEFAULT_DOMAIN_WEIGHTS.items()}

    buckets: dict[int, list[str]] = {e: [] for e in range(12)}
    dom_chars: dict[int, int] = {e: 0 for e in range(12)}
    sources_log: dict[str, list[str]] = {str(e): [] for e in range(12)}

    def _add(eid: int, items: list[str], src_note: str | None = None) -> None:
        cap = targets[eid]
        added_c = 0
        added_n = 0
        for s in items:
            if dom_chars[eid] >= cap:
                break
            buckets[eid].append(s)
            dom_chars[eid] += len(s)
            added_c += len(s)
            added_n += 1
        if src_note and added_n:
            sources_log[str(eid)].append(f"{src_note} ({added_n} docs, {added_c:,} chars)")

    # 1. CPython stdlib (Domain 0, PSF)
    print("[1/5] Collecting CPython stdlib...", flush=True)
    py_std = _collect_python_stdlib(max_chars=min(4_000_000, targets[0]))
    _add(0, py_std, "CPython stdlib (PSF)")

    # 2. OSS GitHub codeload tarballs in parallel (Domains 0, 1, 2, 3, 4, 5, 6, 7, 11)
    print(f"[2/5] Fetching {len(OSS_TARBALLS)} OSS GitHub codeload tarballs ({args.workers} workers)...", flush=True)
    tar_results: list[tuple[str, dict[int, list[str]], str | None]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_harvest_tarball, spec) for spec in OSS_TARBALLS]
        for fut in as_completed(futs):
            label, harv, err = fut.result()
            if err:
                print(f"  [warn] tarball failed {label}: {err}", flush=True)
            else:
                got = {k: sum(len(s) for s in v) for k, v in harv.items() if v}
                print(f"  [ok] {label}: {sum(got.values()):,} chars {got}", flush=True)
            tar_results.append((label, harv, err))
    # Sort deterministically by repo label so held-out trailing slice stays reproducible by repo
    tar_results.sort(key=lambda x: x[0])
    for label, harv, err in tar_results:
        if err:
            continue
        for eid, texts in harv.items():
            if texts:
                _add(eid, texts, label)

    # 3. Project Gutenberg public-domain books in parallel (Domains 5, 9, 10, 11)
    gb_jobs: list[tuple[int, int, str]] = (
        [(9, gid, lbl) for gid, lbl in GUTENBERG_EXPOS]
        + [(10, gid, lbl) for gid, lbl in GUTENBERG_CREATIVE]
        + [(11, gid, f"{lang}:{lbl}") for lang, gid, lbl in GUTENBERG_MULTI]
    )
    print(f"[3/5] Fetching {len(gb_jobs)} Project Gutenberg public-domain books...", flush=True)
    gb_results: list[tuple[int, str, list[str], str | None]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(4, args.workers))) as pool:
        fut_map = {pool.submit(_fetch_gutenberg_book, gid, lbl): (eid, gid, lbl) for eid, gid, lbl in gb_jobs}
        for fut in as_completed(fut_map):
            eid, gid, lbl = fut_map[fut]
            name, chunks, err = fut.result()
            if err:
                print(f"  [warn] gutenberg failed {name}: {err}", flush=True)
            else:
                print(f"  [ok] d{eid} {name}: {len(chunks)} chunks, {sum(len(c) for c in chunks):,} chars", flush=True)
            gb_results.append((eid, name, chunks, err))
    gb_results.sort(key=lambda x: (x[0], x[1]))
    for eid, name, chunks, err in gb_results:
        if not err and chunks:
            _add(eid, chunks, name)

    # 4. Polite throttled Wikipedia extracts (Domains 9, 11 — stop cleanly on HTTP 429)
    print("[4/5] Fetching polite throttled Wikipedia extracts...", flush=True)
    if dom_chars[9] < targets[9]:
        for title in WIKI_EN_TITLES:
            if dom_chars[9] >= targets[9]:
                break
            try:
                ext = _fetch_wiki_extract("en", title)
                if len(ext) >= 400:
                    _add(9, [ext[:25_000]], f"en.wikipedia:{title} (CC-BY-SA)")
                time.sleep(0.4)
            except Exception as exc:
                print(f"  [warn] wiki en stopped/failed ({title}): {exc}", flush=True)
                if "429" in str(exc):
                    break
    if dom_chars[11] < targets[11]:
        for lang, title in WIKI_MULTI_TITLES:
            if dom_chars[11] >= targets[11]:
                break
            try:
                ext = _fetch_wiki_extract(lang, title)
                if len(ext) >= 300:
                    _add(11, [ext[:20_000]], f"{lang}.wikipedia:{title} (CC-BY-SA)")
                time.sleep(0.4)
            except Exception as exc:
                print(f"  [warn] wiki {lang} stopped/failed ({title}): {exc}", flush=True)
                if "429" in str(exc):
                    break

    # 5. Deterministic procedural generators to fill structured domains cleanly to target
    print("[5/5] Generating diverse deterministic procedural structured domains...", flush=True)
    if dom_chars[3] < targets[3]:
        _add(3, _gen_shell_sql_ops_to_target(rng, targets[3] - dom_chars[3]), "procedural:shell_sql_ops_8arch_v2")
    if dom_chars[4] < targets[4]:
        _add(4, _gen_json_tools_to_target(rng, targets[4] - dom_chars[4]), "procedural:json_tool_8arch_v2")
    if dom_chars[5] < targets[5]:
        _add(5, _gen_math_latex_to_target(rng, targets[5] - dom_chars[5]), "procedural:math_latex_12arch_v2")
    if dom_chars[6] < targets[6]:
        _add(6, _gen_quant_tables_to_target(rng, targets[6] - dom_chars[6]), "procedural:quant_tables_8arch_v2")
    if dom_chars[8] < targets[8]:
        _add(8, _gen_think_reason_to_target(rng, targets[8] - dom_chars[8]), "procedural:think_reason_12arch_v2")

    # Write per-domain JSONL cleanly + manifest
    manifest: dict[str, object] = {
        "policy": "100% public, permissively licensed OSS, public-domain texts, CC-BY-SA extracts, or deterministic procedural data; zero private/local user files.",
        "seed": 20261229,
        "target_chars": args.target_chars,
        "domains": {},
    }
    total_chars = 0
    for eid in range(12):
        out_p = OUT_DIR / f"domain_{eid:02d}.jsonl"
        with out_p.open("w", encoding="utf-8") as fp:
            for text in buckets[eid]:
                fp.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        chars = sum(len(t) for t in buckets[eid])
        total_chars += chars
        manifest["domains"][str(eid)] = {
            "docs": len(buckets[eid]),
            "chars": chars,
            "target_chars": targets[eid],
            "sources": sources_log[str(eid)],
        }
        print(f"  domain_{eid:02d}: {len(buckets[eid]):5d} docs, {chars:>10,} chars (target {targets[eid]:>10,})", flush=True)

    manifest["total_chars"] = total_chars
    (OUT_DIR / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE public corpus saved to {OUT_DIR} ({total_chars:,} chars total)", flush=True)


if __name__ == "__main__":
    main()
