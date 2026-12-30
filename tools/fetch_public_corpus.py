#!/usr/bin/env python3
"""Assemble a clean, reproducible, 100% public 12-theme corpus for NanoBranch pack compilation.

Strictly ZERO private/local files, APC caches, or personal repositories are read.
All sources are either permissively licensed public OSS/API/public-domain texts or
deterministic procedural generators covering structured JSON, SQL/Ops, math/LaTeX,
Markdown tables, and reasoning traces.
"""

from __future__ import annotations

import json
import pathlib
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path

OUT_DIR = Path.home() / ".cache" / "nanobranch" / "public_corpus"
UA = "nanobranch-corpus-builder/0.1 (Apache-2.0 open-source research)"

THINK_OPEN_PH = "<|NB_THINK_OPEN|>"
THINK_CLOSE_PH = "<|NB_THINK_CLOSE|>"

# Public permissively licensed source files (GitHub raw URLs)
OSS_URLS: dict[int, list[tuple[str, str]]] = {
    1: [  # CODE_C_SYS (MIT / Apache-2.0)
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/speculative.h", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/ngram-mod.h", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/ngram-mod.cpp", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/sampling.h", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/sampling.cpp", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/common.h", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/include/llama.h", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-vocab.cpp", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-sampling.cpp", "MIT"),
        ("https://raw.githubusercontent.com/ashhart/TensorFold/main/include/tensorfold.h", "Apache-2.0"),
        ("https://raw.githubusercontent.com/ashhart/TensorFold/main/zig/src/core/suffix_drafter/drafter.zig", "Apache-2.0"),
        ("https://raw.githubusercontent.com/ashhart/TensorFold/main/zig/src/core/suffix_drafter/automaton.zig", "Apache-2.0"),
        ("https://raw.githubusercontent.com/ashhart/TensorFold/main/zig/src/core/spec_tree_universal/drafting.zig", "Apache-2.0"),
        ("https://raw.githubusercontent.com/ml-explore/mlx/main/mlx/array.h", "MIT"),
        ("https://raw.githubusercontent.com/ml-explore/mlx/main/mlx/ops.h", "MIT"),
    ],
    2: [  # CODE_WEB (MIT / Apache-2.0)
        ("https://raw.githubusercontent.com/vitejs/vite/main/packages/vite/src/node/config.ts", "MIT"),
        ("https://raw.githubusercontent.com/vitejs/vite/main/packages/vite/src/node/server/index.ts", "MIT"),
        ("https://raw.githubusercontent.com/vitejs/vite/main/packages/vite/src/node/build.ts", "MIT"),
        ("https://raw.githubusercontent.com/vitejs/vite/main/packages/vite/src/node/utils.ts", "MIT"),
        ("https://raw.githubusercontent.com/preactjs/preact/main/src/diff/index.js", "MIT"),
        ("https://raw.githubusercontent.com/preactjs/preact/main/src/component.js", "MIT"),
        ("https://raw.githubusercontent.com/preactjs/preact/main/src/create-element.js", "MIT"),
        ("https://raw.githubusercontent.com/preactjs/preact/main/hooks/src/index.js", "MIT"),
    ],
    7: [  # MD_TECH_DOC (MIT / Apache-2.0)
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/README.md", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/build.md", "MIT"),
        ("https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md", "MIT"),
        ("https://raw.githubusercontent.com/ashhart/TensorFold/main/README.md", "Apache-2.0"),
        ("https://raw.githubusercontent.com/Blaizzy/mlx-vlm/main/README.md", "MIT"),
        ("https://raw.githubusercontent.com/ml-explore/mlx/main/README.md", "MIT"),
        ("https://raw.githubusercontent.com/exo-explore/exo/main/README.md", "GPL-3.0-docs"),
    ],
}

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
    ("fr", "Apprentissage_automatique"), ("fr", "Prédiction_de_branchement"), ("fr", "Graphe_orienté_acyclique"),
    ("de", "Maschinelles_Lernen"), ("de", "Sprungvorhersage"), ("de", "Speichersystem"),
    ("es", "Aprendizaje_automático"), ("es", "Predictor_de_salto"), ("es", "Árbol_de_prefijos"),
]

GUTENBERG_URLS = [
    ("https://www.gutenberg.org/cache/epub/1342/pg1342.txt", "Pride and Prejudice (PD)"),
    ("https://www.gutenberg.org/cache/epub/84/pg84.txt", "Frankenstein (PD)"),
    ("https://www.gutenberg.org/cache/epub/2701/pg2701.txt", "Moby-Dick (PD)"),
]


def _fetch_text(url: str, max_bytes: int = 350_000) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = r.read(max_bytes)
    return raw.decode("utf-8", errors="ignore")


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


def _gen_json_tools(rng: random.Random, n_docs: int = 220) -> list[str]:
    tools = [
        "read_file", "write_file", "edit_file", "run_command", "search_web",
        "query_sql", "deploy_service", "inspect_cluster", "fetch_metrics",
        "list_objects", "create_ticket", "update_schema", "run_benchmark",
    ]
    envs = ["prod", "staging", "dev", "canary", "us-east-1", "eu-west-1"]
    statuses = ["pending", "running", "succeeded", "failed", "queued", "verified"]
    docs: list[str] = []
    for d in range(n_docs):
        items = []
        for k in range(rng.randint(6, 14)):
            tid = f"task_{d * 20 + k:04d}"
            tool = rng.choice(tools)
            env = rng.choice(envs)
            st = rng.choice(statuses)
            lat = round(rng.uniform(0.4, 240.0), 2)
            tok = rng.randint(64, 16384)
            obj = {
                "id": tid,
                "type": "function",
                "function": {
                    "name": tool,
                    "arguments": {
                        "target": f"svc_{rng.randint(1, 90)}",
                        "environment": env,
                        "status": st,
                        "timeout_ms": rng.choice([500, 1000, 5000, 15000, 30000]),
                        "max_tokens": tok,
                        "latency_ms": lat,
                        "retry": rng.choice([True, False]),
                    },
                },
                "metrics": {
                    "p50_ms": round(lat * 0.85, 2),
                    "p95_ms": round(lat * 1.45, 2),
                    "accepted_tokens": rng.randint(0, 10),
                    "drafted_tokens": rng.randint(1, 10),
                },
            }
            items.append(obj)
        docs.append(json.dumps({"request_id": f"req_{d:05d}", "status": "ok", "tool_calls": items}, indent=2))
    return docs


def _gen_shell_sql_ops(rng: random.Random, n_docs: int = 160) -> list[str]:
    svcs = ["api-gateway", "inference-worker", "metrics-collector", "cache-proxy", "scheduler", "indexer"]
    tables = ["requests", "telemetry_events", "deployments", "model_runs", "benchmark_results", "cache_stats"]
    cols = ["created_at", "service_name", "region", "status_code", "latency_ms", "tokens_per_sec", "memory_gb"]
    docs: list[str] = []
    for d in range(n_docs):
        svc = rng.choice(svcs)
        ns = rng.choice(["default", "prod", "staging", "ml-serving"])
        tbl = rng.choice(tables)
        c1, c2 = rng.sample(cols, 2)
        tag = f"v{rng.randint(1, 9)}.{rng.randint(0, 15)}.{rng.randint(0, 30)}"
        txt = (
            f"#!/usr/bin/env bash\nset -euo pipefail\n\n"
            f"NAMESPACE=\"{ns}\"\nSERVICE=\"{svc}\"\nIMAGE_TAG=\"{tag}\"\n"
            f"kubectl -n \"${{NAMESPACE}}\" rollout status \"deployment/${{SERVICE}}\" --timeout=120s\n"
            f"kubectl -n \"${{NAMESPACE}}\" get pods -l \"app=${{SERVICE}}\" -o wide\n"
            f"curl -sf \"http://127.0.0.1:8080/healthz\" | jq -r '.status'\n\n"
            f"SELECT {c1}, {c2}, COUNT(*) AS total_rows, AVG(latency_ms) AS avg_latency\n"
            f"FROM {tbl}\n"
            f"WHERE service_name = '{svc}' AND created_at >= NOW() - INTERVAL '{rng.randint(1, 24)} hours'\n"
            f"GROUP BY {c1}, {c2}\n"
            f"ORDER BY total_rows DESC\nLIMIT {rng.choice([10, 25, 50, 100])};\n\n"
            f"apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: {svc}\n  namespace: {ns}\n"
            f"spec:\n  replicas: {rng.randint(2, 8)}\n  template:\n    spec:\n      containers:\n"
            f"        - name: {svc}\n          image: ghcr.io/example/{svc}:{tag}\n"
            f"          ports:\n            - containerPort: {rng.choice([8000, 8080, 9090])}\n"
        )
        docs.append(txt)
    return docs


def _gen_math_latex(rng: random.Random, n_docs: int = 160) -> list[str]:
    docs: list[str] = []
    for d in range(n_docs):
        a = rng.randint(2, 9)
        b = rng.randint(1, 8)
        c = rng.randint(2, 6)
        n = rng.randint(4, 16)
        lam = rng.randint(2, 7)
        txt = (
            f"\\section{{Problem {d + 1}: Recurrence and Convergence}}\n"
            f"Consider the linear recurrence relation\n"
            f"\\[\n  x_n = {a} x_{{n-1}} - {b} x_{{n-2}} + {c}^n, \\qquad n \\ge 2.\n\\]\n"
            f"The characteristic polynomial of the homogeneous equation is\n"
            f"\\[\n  r^2 - {a} r + {b} = 0 \\implies r = \\frac{{{a} \\pm \\sqrt{{{a*a} - {4*b}}}}}{{2}}.\n\\]\n"
            f"Let $P(x) = \\sum_{{i=1}}^{{{n}}} p_i$ with $\\sum_{{i=1}}^{{{n}}} p_i = 1$. "
            f"For any discrete candidate $d \\in \\mathcal{{V}}$, define $\\alpha = P(d)$ and "
            f"the residual distribution\n"
            f"\\[\n  P_{{\\mathrm{{res}}}}(x) = \\frac{{P(x)}}{{1 - P(d)}} \\quad \\text{{for }} x \\neq d.\n\\]\n"
            f"By the law of total probability, for every $x \\in \\mathcal{{V}} \\setminus \\{{d\\}}$,\n"
            f"\\[\n  \\Pr[Y = x] = (1 - \\alpha) \\cdot \\frac{{P(x)}}{{1 - P(d)}} = P(x).\n\\]\n"
            f"Similarly, the expected amortized step cost satisfies\n"
            f"\\[\n  E[T / \\text{{tok}} \\mid W] = \\frac{{T(W+1) + (1 - \\prod_{{i=1}}^{{W}} p_i) T_{{\\mathrm{{replay}}}}}}"
            f"{{1 + \\sum_{{j=1}}^{{W}} \\prod_{{i=1}}^{{j}} p_i}} \\le \\frac{{T(1)}}{{\\lambda_{{{lam}}}}}.\n\\]\n"
        )
        docs.append(txt)
    return docs


def _gen_quant_tables(rng: random.Random, n_docs: int = 160) -> list[str]:
    models = ["Model-A", "Model-B", "Model-C", "Model-D", "Baseline", "Candidate"]
    docs: list[str] = []
    for d in range(n_docs):
        rows = [
            "| Configuration | Latency (ms) | Throughput (tok/s) | Speedup | Hit Rate | Memory (GiB) | Exact |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        base_ms = rng.uniform(14.0, 28.0)
        for m in models:
            mult = rng.uniform(0.48, 1.05)
            ms = base_ms * mult
            tps = 1000.0 / ms
            sp = base_ms / ms
            hr = rng.uniform(45.0, 94.0)
            mem = rng.uniform(32.0, 104.0)
            rows.append(f"| `{m}_{d}` | {ms:.2f} | {tps:.2f} | {sp:.2f}x | {hr:.1f}% | {mem:.2f} | EXACT |")
        rows.append("")
        rows.append(f"Summary for run `{d:04d}`: peak gross margin {rng.uniform(48.0, 74.0):.1f}%, "
                    f"yield {rng.uniform(78.0, 97.5):.1f}%, delta +{rng.randint(15, 240)} bps.")
        docs.append("\n".join(rows))
    return docs


def _gen_think_reason(rng: random.Random, n_docs: int = 180) -> list[str]:
    docs: list[str] = []
    for d in range(n_docs):
        x = rng.randint(11, 97)
        y = rng.randint(3, 29)
        z = rng.randint(2, 17)
        bw = rng.choice([400, 600, 800, 1200])
        gb = round(rng.uniform(3.2, 12.8), 2)
        floor = round(gb / bw * 1000.0, 2)
        txt = (
            f"{THINK_OPEN_PH}\n"
            f"Let's carefully analyze problem {d + 1}.\n"
            f"Step 1: Compute the baseline quantity ({x} * {y}) + {z} = {x * y + z}.\n"
            f"Step 2: Check the memory bandwidth wire floor: {gb} GB at {bw} GB/s gives {floor} ms/token.\n"
            f"Step 3: Verify whether the edge case produces a negative value. Since {x} > {z}, it remains positive.\n"
            f"Wait — let's double-check the units: GB divided by GB/s gives seconds, multiplied by 1000 gives milliseconds.\n"
            f"Therefore, the final verified answer is {x * y + z} with wire floor {floor} ms.\n"
            f"{THINK_CLOSE_PH}\n"
            f"The result is **{x * y + z}**, and the bandwidth floor is **{floor} ms/token**."
        )
        docs.append(txt)
    return docs


def _collect_python_stdlib(max_chars: int = 750_000) -> list[str]:
    # PSF-licensed public CPython standard library only (exclude site-packages!)
    lib_dir = Path(sys.base_prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    out: list[str] = []
    total = 0
    if not lib_dir.is_dir():
        return out
    for p in sorted(lib_dir.glob("*.py")):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if 500 <= len(txt) <= 80_000:
            out.append(txt)
            total += len(txt)
            if total >= max_chars:
                break
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261229)
    manifest: dict[str, object] = {
        "policy": "100% public, permissively licensed or deterministic procedural data; zero private/local user files.",
        "seed": 20261229,
        "domains": {},
    }

    buckets: dict[int, list[str]] = {e: [] for e in range(12)}
    sources_log: dict[str, list[str]] = {str(e): [] for e in range(12)}

    # 0: CODE_PY (CPython stdlib, PSF license)
    py_docs = _collect_python_stdlib()
    buckets[0].extend(py_docs)
    sources_log["0"].append(f"CPython stdlib PSF ({len(py_docs)} files)")

    # 1, 2, 7: Public OSS GitHub raw files
    for eid, entries in OSS_URLS.items():
        for url, lic in entries:
            try:
                txt = _fetch_text(url, max_bytes=120_000)
                if len(txt) >= 300:
                    buckets[eid].append(txt)
                    sources_log[str(eid)].append(f"{url} ({lic}, {len(txt)} chars)")
            except Exception as exc:
                print(f"[warn] fetch failed {url}: {exc}", flush=True)

    # 3, 4, 5, 6, 8: Deterministic procedural domains
    buckets[3] = _gen_shell_sql_ops(rng)
    sources_log["3"].append("procedural:shell_sql_k8s_v1")
    buckets[4] = _gen_json_tools(rng)
    sources_log["4"].append("procedural:json_tool_calls_v1")
    buckets[5] = _gen_math_latex(rng)
    sources_log["5"].append("procedural:math_latex_v1")
    buckets[6] = _gen_quant_tables(rng)
    sources_log["6"].append("procedural:quant_md_tables_v1")
    buckets[8] = _gen_think_reason(rng)
    sources_log["8"].append("procedural:think_reason_v1")

    # 9: PROSE_EXPOS (Wikipedia EN, CC-BY-SA)
    for title in WIKI_EN_TITLES:
        try:
            txt = _fetch_wiki_extract("en", title)
            if len(txt) >= 400:
                buckets[9].append(txt[:25_000])
                sources_log["9"].append(f"en.wikipedia.org:{title} (CC-BY-SA)")
        except Exception as exc:
            print(f"[warn] wiki en failed {title}: {exc}", flush=True)

    # 10: PROSE_CREATIVE (Project Gutenberg, public domain)
    for url, label in GUTENBERG_URLS:
        try:
            txt = _fetch_text(url, max_bytes=90_000)
            if len(txt) >= 1000:
                # Skip Gutenberg header boilerplate
                start = txt.find("*** START OF")
                if start >= 0:
                    nl = txt.find("\n", start)
                    if nl >= 0:
                        txt = txt[nl + 1 :]
                buckets[10].append(txt[:65_000])
                sources_log["10"].append(f"{url} ({label})")
        except Exception as exc:
            print(f"[warn] gutenberg failed {url}: {exc}", flush=True)

    # 11: MULTILINGUAL_DATA (Multilingual Wikipedia, CC-BY-SA)
    for lang, title in WIKI_MULTI_TITLES:
        try:
            txt = _fetch_wiki_extract(lang, title)
            if len(txt) >= 300:
                buckets[11].append(txt[:20_000])
                sources_log["11"].append(f"{lang}.wikipedia.org:{title} (CC-BY-SA)")
        except Exception as exc:
            print(f"[warn] wiki {lang} failed {title}: {exc}", flush=True)

    # Save per-domain JSONL cleanly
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
            "sources": sources_log[str(eid)],
        }
        print(f"  domain_{eid:02d}: {len(buckets[eid]):3d} docs, {chars:>9,} chars", flush=True)

    manifest["total_chars"] = total_chars
    (OUT_DIR / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE public corpus saved to {OUT_DIR} ({total_chars:,} chars total)", flush=True)


if __name__ == "__main__":
    main()
