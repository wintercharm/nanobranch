#!/usr/bin/env python3
"""Assemble a clean, reproducible, 100% real public 12-theme corpus (v3, ~25-30M tokens).

Strictly ZERO private/local files, APC caches, personal repositories, or synthetic toy
boilerplate templates. Every single domain is sourced from:
  - CPython standard library (PSF license)
  - 27 permissively licensed public OSS GitHub codeload tarballs (MIT / Apache-2.0 / BSD-3)
  - 7 ungated Apache-2.0 / MIT Hugging Face LLM datasets (real reasoning traces, real
    competition LaTeX math, real tool-calling/JSON schemas, real SQL, real finance QA)
  - Public-domain Project Gutenberg classics (normalized CRLF, paragraph-split)
  - Polite throttled Wikipedia CC-BY-SA extracts (stops cleanly on HTTP 429)
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

OUT_DIR = Path.home() / ".cache" / "nanobranch" / "public_corpus"
HF_CACHE = Path.home() / ".cache" / "nanobranch" / "hf_datasets"
UA = "nanobranch-corpus-builder/0.3 (Apache-2.0 open-source research)"

THINK_OPEN_PH = "<|NB_THINK_OPEN|>"
THINK_CLOSE_PH = "<|NB_THINK_CLOSE|>"

# Default per-domain character budgets (sum = 114.0M chars ~= 26-30M real unique tokens)
DEFAULT_DOMAIN_WEIGHTS: dict[int, float] = {
    0: 9.5,   # CODE_PY
    1: 9.5,   # CODE_C_SYS
    2: 9.5,   # CODE_WEB
    3: 9.5,   # SHELL_SQL_OPS
    4: 9.5,   # JSON_TOOL
    5: 9.5,   # MATH_LATEX
    6: 9.5,   # QUANT_TABLE
    7: 9.5,   # MD_TECH_DOC
    8: 9.5,   # THINK_REASON
    9: 9.5,   # PROSE_EXPOS
    10: 9.5,  # PROSE_CREATIVE
    11: 9.5,  # MULTILINGUAL_DATA
}

# GitHub codeload tarballs: (org, repo, branch, license, primary_domain_or_None)
OSS_TARBALLS: list[tuple[str, str, str, str, int | None]] = [
    # Python + ML Python (Domain 0)
    ("pallets", "flask", "main", "BSD-3-Clause", 0),
    ("psf", "requests", "main", "Apache-2.0", 0),
    ("fastapi", "fastapi", "master", "MIT", 0),
    ("pydantic", "pydantic", "main", "MIT", 0),
    ("pytest-dev", "pytest", "main", "MIT", 0),
    ("encode", "httpx", "master", "BSD-3-Clause", 0),
    ("Textualize", "rich", "main", "MIT", 0),
    ("ml-explore", "mlx-examples", "main", "MIT", 0),
    ("karpathy", "nanoGPT", "master", "MIT", 0),
    ("karpathy", "minbpe", "master", "MIT", 0),
    ("tinygrad", "tinygrad", "master", "MIT", 0),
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
]

WIKI_MULTI_TITLES = [
    ("zh", "机器学习"), ("zh", "注意力机制"), ("ja", "機械学習"),
    ("ko", "기계_학습"), ("fr", "Apprentissage_automatique"),
    ("de", "Maschinelles_Lernen"), ("es", "Aprendizaje_automático"),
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
_RE_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_RE_THINK_XML = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
_RE_STRATOS_THOUGHT = re.compile(r"<\|begin_of_thought\|>\s*(.*?)\s*<\|end_of_thought\|>", re.DOTALL)
_RE_STRATOS_SOL = re.compile(r"<\|begin_of_solution\|>\s*(.*?)\s*<\|end_of_solution\|>", re.DOTALL)
_RE_MATH_HINT = re.compile(r"(\\frac|\\boxed|\\sum|\\int|\\\[|\\sqrt|\\alpha|\\beta|\\theta)")
_RE_CODE_FENCE = re.compile(r"```")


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
    return b"\x00" not in raw[:4096]


def _harvest_tarball(spec: tuple[str, str, str, str, int | None]) -> tuple[str, dict[int, list[str]], str | None]:
    org, repo, branch, lic, _primary = spec
    label = f"{org}/{repo}@{branch} ({lic})"
    url = f"https://codeload.github.com/{org}/{repo}/tar.gz/refs/heads/{branch}"
    harvested: dict[int, list[str]] = {e: [] for e in (0, 1, 2, 3, 4, 5, 6, 7, 11)}
    per_dom_cap = {
        0: 2_800_000, 1: 2_800_000, 2: 2_800_000,
        3: 2_000_000, 4: 1_800_000, 5: 1_800_000,
        6: 1_200_000, 7: 2_200_000, 11: 600_000,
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


def _collect_python_stdlib(max_chars: int = 3_000_000) -> list[str]:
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
# Hugging Face ungated Apache-2.0 / MIT real LLM dataset harvesters
# ---------------------------------------------------------------------------

def _hf_download(repo_id: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    sub = HF_CACHE / repo_id.replace("/", "__")
    sub.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(sub),
    )
    return Path(p)


def _parse_conv_list(val: Any) -> list[dict[str, Any]]:
    if isinstance(val, list):
        return [x for x in val if isinstance(x, dict)]
    if isinstance(val, str):
        try:
            obj = json.loads(val)
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
        except json.JSONDecodeError:
            return []
    return []


def _conv_role(msg: dict[str, Any]) -> str:
    return str(msg.get("from") or msg.get("role") or "").lower()


def _conv_text(msg: dict[str, Any]) -> str:
    v = msg.get("value")
    if v is None:
        v = msg.get("content")
    return str(v) if v is not None else ""


def _harvest_hf_datasets() -> dict[int, list[tuple[str, list[str]]]]:
    """Download & harvest all 7 ungated Apache-2.0 / MIT HF datasets into domain-tagged chunks."""
    import pyarrow.parquet as pq

    out: dict[int, list[tuple[str, list[str]]]] = {e: [] for e in range(12)}

    # 1. simplescaling/s1K-1.1 (MIT) -> THINK_REASON (8) + MATH_LATEX (5)
    try:
        p = _hf_download("simplescaling/s1K-1.1", "data/train-00000-of-00001.parquet")
        tbl = pq.read_table(p, columns=[
            c for c in ("cot_type", "deepseek_thinking_trajectory", "deepseek_attempt",
                        "gemini_thinking_trajectory", "gemini_attempt")
            if c in pq.read_schema(p).names
        ])
        d_think: list[str] = []
        d_math: list[str] = []
        for row in tbl.to_pylist():
            ctype = str(row.get("cot_type") or "").lower()
            for tk, ak in (("deepseek_thinking_trajectory", "deepseek_attempt"),
                           ("gemini_thinking_trajectory", "gemini_attempt")):
                th = str(row.get(tk) or "").strip()
                at = str(row.get(ak) or "").strip()
                if len(th) >= 80 and len(at) >= 40:
                    d_think.append(f"{THINK_OPEN_PH}\n{th[:12_000]}\n{THINK_CLOSE_PH}\n{at[:4_000]}")
                if len(at) >= 120 and (ctype == "math" or _RE_MATH_HINT.search(at)):
                    d_math.append(at[:8_000])
        out[8].append(("hf:simplescaling/s1K-1.1 (MIT)", d_think))
        out[5].append(("hf:simplescaling/s1K-1.1 (MIT)", d_math))
        print(f"  [ok] s1K-1.1: think={len(d_think)}, math={len(d_math)}", flush=True)
    except Exception as exc:
        print(f"  [warn] s1K-1.1 failed: {exc}", flush=True)

    # 2. bespokelabs/Bespoke-Stratos-17k (Apache-2.0) -> THINK (8), MATH (5), QUANT (6), PROSE_EXPOS (9)
    try:
        p = _hf_download("bespokelabs/Bespoke-Stratos-17k", "data/train-00000-of-00001.parquet")
        tbl = pq.read_table(p, columns=["conversations"])
        d_think, d_math, d_quant, d_prose = [], [], [], []
        c_think = c_math = c_quant = c_prose = 0
        for row in tbl.to_pylist():
            convs = _parse_conv_list(row.get("conversations"))
            for msg in convs:
                if _conv_role(msg) not in ("assistant", "gpt"):
                    continue
                val = _conv_text(msg)
                if not val:
                    continue
                tm = _RE_STRATOS_THOUGHT.search(val)
                sm = _RE_STRATOS_SOL.search(val)
                if tm and c_think < 4_200_000:
                    thought = tm.group(1).strip()[:10_000]
                    sol = sm.group(1).strip()[:4_000] if sm else ""
                    if len(thought) >= 100:
                        doc = f"{THINK_OPEN_PH}\n{thought}\n{THINK_CLOSE_PH}" + (f"\n{sol}" if sol else "")
                        d_think.append(doc)
                        c_think += len(doc)
                sol_txt = sm.group(1).strip() if sm else val.strip()
                if len(sol_txt) < 150:
                    continue
                sol_txt = sol_txt[:8_000]
                has_math = len(_RE_MATH_HINT.findall(sol_txt)) >= 2
                has_tbl = bool(_RE_MD_TABLE.search(sol_txt))
                has_code = bool(_RE_CODE_FENCE.search(sol_txt))
                if has_tbl and c_quant < 3_500_000:
                    d_quant.append(sol_txt)
                    c_quant += len(sol_txt)
                elif has_math and c_math < 4_200_000:
                    d_math.append(sol_txt)
                    c_math += len(sol_txt)
                elif not has_math and not has_code and not has_tbl and c_prose < 4_800_000 and len(sol_txt) >= 250:
                    d_prose.append(sol_txt)
                    c_prose += len(sol_txt)
            if c_think >= 4_200_000 and c_math >= 4_200_000 and c_quant >= 3_500_000 and c_prose >= 4_800_000:
                break
        out[8].append(("hf:bespokelabs/Bespoke-Stratos-17k (Apache-2.0)", d_think))
        out[5].append(("hf:bespokelabs/Bespoke-Stratos-17k (Apache-2.0)", d_math))
        out[6].append(("hf:bespokelabs/Bespoke-Stratos-17k (Apache-2.0)", d_quant))
        out[9].append(("hf:bespokelabs/Bespoke-Stratos-17k (Apache-2.0)", d_prose))
        print(f"  [ok] Bespoke-Stratos-17k: think={c_think:,}c math={c_math:,}c quant={c_quant:,}c prose={c_prose:,}c", flush=True)
    except Exception as exc:
        print(f"  [warn] Bespoke-Stratos-17k failed: {exc}", flush=True)

    # 3. interstellarninja/hermes_reasoning_tool_use (Apache-2.0) -> THINK (8) + JSON_TOOL (4)
    try:
        p = _hf_download("interstellarninja/hermes_reasoning_tool_use", "data/train-00000-of-00001.parquet")
        names = pq.read_schema(p).names
        cols = [c for c in ("conversations", "tools") if c in names]
        tbl = pq.read_table(p, columns=cols)
        d_think, d_json = [], []
        c_think = c_json = 0
        for row in tbl.to_pylist():
            convs = _parse_conv_list(row.get("conversations"))
            tools_raw = row.get("tools")
            if tools_raw and c_json < 4_200_000:
                try:
                    t_obj = json.loads(tools_raw) if isinstance(tools_raw, str) else tools_raw
                    t_str = json.dumps({"tools": t_obj}, indent=2, ensure_ascii=False)[:6_000]
                except Exception:
                    t_str = str(tools_raw)[:6_000]
                if len(t_str) >= 80:
                    d_json.append(t_str)
                    c_json += len(t_str)
            for msg in convs:
                role = _conv_role(msg)
                val = _conv_text(msg)
                if not val:
                    continue
                if role in ("assistant", "gpt"):
                    if "<think>" in val and "</think>" in val and c_think < 4_500_000:
                        norm = val.replace("<think>", THINK_OPEN_PH).replace("</think>", THINK_CLOSE_PH)
                        norm = norm[:12_000]
                        if len(norm) >= 120:
                            d_think.append(norm)
                            c_think += len(norm)
                    if c_json < 4_200_000:
                        tcs = _RE_TOOL_CALL.findall(val)
                        if tcs:
                            blk = "\n".join(tc.strip() for tc in tcs if tc.strip())[:6_000]
                            if len(blk) >= 30:
                                d_json.append(blk)
                                c_json += len(blk)
                elif role == "tool" and c_json < 4_200_000:
                    tv = val.strip()[:4_000]
                    if tv.startswith(("{", "[")) and len(tv) >= 40:
                        d_json.append(tv)
                        c_json += len(tv)
            if c_think >= 4_500_000 and c_json >= 4_200_000:
                break
        out[8].append(("hf:interstellarninja/hermes_reasoning_tool_use (Apache-2.0)", d_think))
        out[4].append(("hf:interstellarninja/hermes_reasoning_tool_use (Apache-2.0)", d_json))
        print(f"  [ok] hermes_reasoning_tool_use: think={c_think:,}c json={c_json:,}c", flush=True)
    except Exception as exc:
        print(f"  [warn] hermes_reasoning_tool_use failed: {exc}", flush=True)

    # 4. NousResearch/hermes-function-calling-v1 (Apache-2.0) -> JSON_TOOL (4)
    try:
        d_json = []
        c_json = 0
        for fn in ("func-calling-singleturn.json", "func-calling.json", "json-mode-agentic.json", "json-mode-singleturn.json"):
            if c_json >= 4_500_000:
                break
            p = _hf_download("NousResearch/hermes-function-calling-v1", fn)
            data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            if not isinstance(data, list):
                continue
            for item in data:
                if c_json >= 4_500_000:
                    break
                if not isinstance(item, dict):
                    continue
                chunks: list[str] = []
                tools = item.get("tools")
                if tools:
                    try:
                        to = json.loads(tools) if isinstance(tools, str) else tools
                        chunks.append(json.dumps({"tools": to}, indent=2, ensure_ascii=False)[:3_500])
                    except Exception:
                        pass
                for msg in _parse_conv_list(item.get("conversations")):
                    role = _conv_role(msg)
                    val = _conv_text(msg).strip()
                    if not val:
                        continue
                    if role in ("assistant", "gpt"):
                        tcs = _RE_TOOL_CALL.findall(val)
                        if tcs:
                            chunks.extend(tc.strip()[:2_500] for tc in tcs if tc.strip())
                        elif val.startswith(("{", "[")):
                            chunks.append(val[:4_000])
                    elif role == "tool" and val.startswith(("{", "[")):
                        chunks.append(val[:2_500])
                if chunks:
                    doc = "\n\n".join(chunks)[:8_000]
                    if len(doc) >= 80:
                        d_json.append(doc)
                        c_json += len(doc)
        out[4].append(("hf:NousResearch/hermes-function-calling-v1 (Apache-2.0)", d_json))
        print(f"  [ok] hermes-function-calling-v1: json={c_json:,}c ({len(d_json)} docs)", flush=True)
    except Exception as exc:
        print(f"  [warn] hermes-function-calling-v1 failed: {exc}", flush=True)

    # 5. AI-MO/NuminaMath-CoT (Apache-2.0, single shard) -> MATH_LATEX (5)
    try:
        p = _hf_download("AI-MO/NuminaMath-CoT", "data/train-00000-of-00005.parquet")
        names = pq.read_schema(p).names
        prob_col = "problem" if "problem" in names else names[0]
        sol_col = "solution" if "solution" in names else (names[1] if len(names) > 1 else names[0])
        tbl = pq.read_table(p, columns=[prob_col, sol_col] if prob_col != sol_col else [prob_col])
        d_math = []
        c_math = 0
        for row in tbl.to_pylist():
            prob = str(row.get(prob_col) or "").strip()
            sol = str(row.get(sol_col) or "").strip() if sol_col != prob_col else ""
            doc = f"Problem:\n{prob}\n\nSolution:\n{sol}" if (prob and sol) else (sol or prob)
            doc = doc[:8_000]
            if len(doc) >= 200 and _RE_MATH_HINT.search(doc):
                d_math.append(doc)
                c_math += len(doc)
                if c_math >= 5_500_000:
                    break
        out[5].append(("hf:AI-MO/NuminaMath-CoT (Apache-2.0)", d_math))
        print(f"  [ok] NuminaMath-CoT: math={c_math:,}c ({len(d_math)} docs)", flush=True)
    except Exception as exc:
        print(f"  [warn] NuminaMath-CoT failed: {exc}", flush=True)

    # 6. gretelai/synthetic_text_to_sql (Apache-2.0) -> SHELL_SQL_OPS (3)
    try:
        p = _hf_download("gretelai/synthetic_text_to_sql", "synthetic_text_to_sql_train.snappy.parquet")
        names = pq.read_schema(p).names
        cols = [c for c in ("sql_prompt", "sql_context", "sql", "sql_explanation") if c in names]
        tbl = pq.read_table(p, columns=cols)
        d_sql = []
        c_sql = 0
        for row in tbl.to_pylist():
            ctx = str(row.get("sql_context") or "").strip()
            sql = str(row.get("sql") or "").strip()
            prompt = str(row.get("sql_prompt") or "").strip()
            expl = str(row.get("sql_explanation") or "").strip()
            if not sql:
                continue
            parts = []
            if prompt:
                parts.append(f"-- {prompt}")
            if ctx:
                parts.append(ctx[:2_000])
            parts.append(sql[:2_000])
            if expl and len(expl) <= 600:
                parts.append(f"-- {expl}")
            doc = "\n".join(parts)
            if len(doc) >= 120:
                d_sql.append(doc)
                c_sql += len(doc)
                if c_sql >= 5_500_000:
                    break
        out[3].append(("hf:gretelai/synthetic_text_to_sql (Apache-2.0)", d_sql))
        print(f"  [ok] synthetic_text_to_sql: sql={c_sql:,}c ({len(d_sql)} docs)", flush=True)
    except Exception as exc:
        print(f"  [warn] synthetic_text_to_sql failed: {exc}", flush=True)

    # 7. gbharti/finance-alpaca (MIT) -> QUANT_TABLE (6)
    try:
        p = _hf_download("gbharti/finance-alpaca", "Cleaned_date.json")
        data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        d_fin = []
        c_fin = 0
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                inst = str(item.get("instruction") or "").strip()
                inp = str(item.get("input") or "").strip()
                resp = str(item.get("output") or "").strip()
                if len(resp) < 150:
                    continue
                parts = [inst]
                if inp:
                    parts.append(inp)
                parts.append(resp)
                doc = "\n\n".join(x for x in parts if x)[:6_000]
                if len(doc) >= 200:
                    d_fin.append(doc)
                    c_fin += len(doc)
                    if c_fin >= 6_000_000:
                        break
        out[6].append(("hf:gbharti/finance-alpaca (MIT)", d_fin))
        print(f"  [ok] finance-alpaca: quant={c_fin:,}c ({len(d_fin)} docs)", flush=True)
    except Exception as exc:
        print(f"  [warn] finance-alpaca failed: {exc}", flush=True)

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-chars", type=int, default=114_000_000, help="Total target chars across 12 domains.")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent HTTP download workers.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)

    w_sum = sum(DEFAULT_DOMAIN_WEIGHTS.values())
    targets = {e: int(args.target_chars * (w / w_sum)) for e, w in DEFAULT_DOMAIN_WEIGHTS.items()}

    buckets: dict[int, list[str]] = {e: [] for e in range(12)}
    dom_chars: dict[int, int] = {e: 0 for e in range(12)}
    sources_log: dict[str, list[str]] = {str(e): [] for e in range(12)}

    def _add(eid: int, items: list[str], src_note: str | None = None, max_add: int | None = None) -> None:
        cap = targets[eid]
        added_c = 0
        added_n = 0
        for s in items:
            if dom_chars[eid] >= cap:
                break
            if max_add is not None and added_c >= max_add:
                break
            buckets[eid].append(s)
            dom_chars[eid] += len(s)
            added_c += len(s)
            added_n += 1
        if src_note and added_n:
            sources_log[str(eid)].append(f"{src_note} ({added_n} docs, {added_c:,} chars)")

    # 1. CPython stdlib (Domain 0, PSF)
    print("[1/5] Collecting CPython stdlib...", flush=True)
    py_std = _collect_python_stdlib(max_chars=min(3_000_000, targets[0]))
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
    tar_results.sort(key=lambda x: x[0])
    # Cap OSS contribution to JSON_TOOL (4) at 2.0M so real LLM tool-calling JSON dominates!
    oss_dom_cap = {4: 2_000_000, 3: 4_500_000}
    oss_added = {k: 0 for k in oss_dom_cap}
    for label, harv, err in tar_results:
        if err:
            continue
        for eid, texts in harv.items():
            if not texts:
                continue
            rem = None
            if eid in oss_dom_cap:
                rem = max(0, oss_dom_cap[eid] - oss_added[eid])
                if rem <= 0:
                    continue
            before = dom_chars[eid]
            _add(eid, texts, label, max_add=rem)
            if eid in oss_dom_cap:
                oss_added[eid] += dom_chars[eid] - before

    # 3. Ungated Apache-2.0 / MIT Hugging Face real LLM datasets (Domains 3, 4, 5, 6, 8, 9)
    print("[3/5] Downloading & harvesting 7 ungated Apache-2.0 / MIT HF LLM datasets...", flush=True)
    hf_data = _harvest_hf_datasets()
    for eid, entries in hf_data.items():
        for src_label, texts in entries:
            if texts:
                _add(eid, texts, src_label)

    # 4. Project Gutenberg public-domain books in parallel (Domains 9, 10, 11)
    gb_jobs: list[tuple[int, int, str]] = (
        [(9, gid, lbl) for gid, lbl in GUTENBERG_EXPOS]
        + [(10, gid, lbl) for gid, lbl in GUTENBERG_CREATIVE]
        + [(11, gid, f"{lang}:{lbl}") for lang, gid, lbl in GUTENBERG_MULTI]
    )
    print(f"[4/5] Fetching {len(gb_jobs)} Project Gutenberg public-domain books...", flush=True)
    gb_results: list[tuple[int, str, list[str], str | None]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(4, args.workers))) as pool:
        fut_map = {pool.submit(_fetch_gutenberg_book, gid, lbl): (eid, gid, lbl) for eid, gid, lbl in gb_jobs}
        for fut in as_completed(fut_map):
            eid, _gid, _lbl = fut_map[fut]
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

    # 5. Polite throttled Wikipedia extracts (Domains 9, 11 — stop cleanly on HTTP 429)
    print("[5/5] Fetching polite throttled Wikipedia extracts...", flush=True)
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

    # Save per-domain JSONL cleanly + manifest
    manifest: dict[str, object] = {
        "version": "v3-real-public-hf-oss",
        "policy": "100% real public data: PSF stdlib, MIT/Apache-2.0/BSD-3 OSS, ungated Apache-2.0/MIT HF LLM datasets, public-domain Gutenberg, CC-BY-SA Wikipedia. Zero private files, zero synthetic boilerplate.",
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
    print(f"DONE real public corpus v3 saved to {OUT_DIR} ({total_chars:,} chars total)", flush=True)


if __name__ == "__main__":
    main()
