"""Unified TokenizerAdapter supporting HF tokenizer.json, Mistral Tekken v15, and tiktoken.model.

Maps every model family cleanly onto:
  - Exact raw byte sequences (`id_to_bytes[tid]`) for Plane-1 Minimized BPE DAWG & NBD1 sentinels
  - Exact UTF-8 display strings (`id_to_str[tid]`) for 32-category morphological classification
  - Universal 288-primitive ISA (256 raw byte ops + 32 canonical control slots)
  - Fast encode()/decode() round-trips preserving special tokens
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

NB_UNIVERSAL_PRIMS = 288
NB_NUM_SENTINELS = 16

CANONICAL_CONTROL_SLOTS: dict[str, int] = {
    "<unk>": 256,
    "[UNK]": 256,
    "<s>": 257,
    "[BOS]": 257,
    "<｜begin▁of▁sentence｜>": 257,
    "<|begin_of_text|>": 257,
    "<|startoftext|>": 257,
    "</s>": 258,
    "[EOS]": 258,
    "<｜end▁of▁sentence｜>": 258,
    "<|endoftext|>": 258,
    "<|end_of_text|>": 258,
    "<pad>": 259,
    "[PAD]": 259,
    "<｜▁pad▁｜>": 259,
    "<|pad|>": 259,
    "<think>": 260,
    "[THINK]": 260,
    "<|thought|>": 260,
    "</think>": 261,
    "[/THINK]": 261,
    "<|/thought|>": 261,
    "<|im_start|>": 262,
    "<|im_end|>": 263,
    "<|end_of_msg|>": 263,
    "<|role_end|>": 263,
    "<|system|>": 264,
    "[SYSTEM_PROMPT]": 264,
    "<|user|>": 265,
    "[INST]": 265,
    "<|assistant|>": 266,
    "[/INST]": 266,
    "<|observation|>": 267,
    "[TOOL_RESULTS]": 267,
    "<tool_call>": 268,
    "[TOOL_CALLS]": 268,
    "<|open|>": 268,
    "</tool_call>": 269,
    "<|close|>": 269,
    "<tool_response>": 270,
    "</tool_response>": 271,
    "[AVAILABLE_TOOLS]": 272,
    "[/AVAILABLE_TOOLS]": 273,
    "<|begin_of_image|>": 274,
    "<|image_pad|>": 274,
    "<|vision_start|>": 274,
    "[IMG]": 274,
    "<|end_of_image|>": 275,
    "<|vision_end|>": 275,
    "<|begin_of_video|>": 276,
    "<|video_pad|>": 276,
    "<|video_start|>": 276,
    "<|end_of_video|>": 277,
    "<|video_end|>": 277,
    "<|begin_of_audio|>": 278,
    "[AUDIO]": 278,
    "<|end_of_audio|>": 279,
    "[gMASK]": 280,
    "[sMASK]": 281,
    "[MASK]": 282,
    "<sop>": 283,
    "<eop>": 284,
}


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = gpt2_unicode_to_bytes()
_SP_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _detect_hf_byte_mode(data: dict) -> str:
    """Detect whether HF tokenizer.json uses GPT-2 ByteLevel, SentencePiece Metaspace, or raw UTF-8."""
    dec = data.get("decoder") or {}
    pre = data.get("pre_tokenizer") or {}

    def _has_type(obj: object, name: str) -> bool:
        if isinstance(obj, dict):
            if obj.get("type") == name:
                return True
            for v in obj.values():
                if _has_type(v, name):
                    return True
        elif isinstance(obj, list):
            return any(_has_type(x, name) for x in obj)
        return False

    if _has_type(dec, "ByteLevel") or _has_type(pre, "ByteLevel"):
        return "gpt2_bytelevel"
    if _has_type(dec, "ByteFallback") or _has_type(dec, "Metaspace") or _has_type(pre, "Metaspace"):
        return "metaspace"
    # Empirical fallback: check if GPT-2 space glyph 'Ġ' dominates vocab keys
    vocab = data.get("model", {}).get("vocab", {})
    sample = list(vocab.keys())[:2000]
    g_hits = sum(1 for k in sample if k.startswith("\u0120"))
    if g_hits >= 50:
        return "gpt2_bytelevel"
    return "utf8_raw"


def _token_str_to_bytes(tok_str: str, mode: str) -> bytes:
    if mode == "gpt2_bytelevel":
        out = bytearray()
        for ch in tok_str:
            bv = _U2B.get(ch)
            if bv is not None:
                out.append(bv)
            else:
                out.extend(ch.encode("utf-8"))
        return bytes(out)
    if mode == "metaspace":
        m = _SP_BYTE_RE.match(tok_str)
        if m:
            return bytes([int(m.group(1), 16)])
        return tok_str.replace("\u2581", " ").encode("utf-8")
    return tok_str.encode("utf-8")


@dataclass
class _TekkenBackend:
    enc: object
    num_special: int
    special_str_to_id: dict[str, int]
    special_id_to_str: dict[int, str]
    special_regex: Optional[re.Pattern]
    id_to_bytes: dict[int, bytes]

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        if self.special_regex is None:
            return [r + self.num_special for r in self.enc.encode_ordinary(text)]
        out: list[int] = []
        pos = 0
        for m in self.special_regex.finditer(text):
            if m.start() > pos:
                chunk = text[pos : m.start()]
                out.extend(r + self.num_special for r in self.enc.encode_ordinary(chunk))
            out.append(self.special_str_to_id[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(r + self.num_special for r in self.enc.encode_ordinary(text[pos:]))
        return out

    def decode(self, ids: Sequence[int], skip_special: bool = False) -> str:
        raw = bytearray()
        parts: list[str] = []
        for tid in ids:
            tid_i = int(tid)
            sp = self.special_id_to_str.get(tid_i)
            if sp is not None:
                if raw:
                    parts.append(raw.decode("utf-8", errors="replace"))
                    raw.clear()
                if not skip_special:
                    parts.append(sp)
                continue
            b = self.id_to_bytes.get(tid_i)
            if b is not None:
                raw.extend(b)
        if raw:
            parts.append(raw.decode("utf-8", errors="replace"))
        return "".join(parts)


class TokenizerAdapter:
    """Unified adapter over HF tokenizer.json, Mistral Tekken v15, and tiktoken.model."""

    def __init__(
        self,
        *,
        source_path: Path,
        fmt: str,
        vocab_size: int,
        base_id_to_bytes: dict[int, bytes],
        special_id_to_str: dict[int, str],
        id_to_str: dict[int, str],
        str_to_id: dict[str, int],
        think_open_id: int,
        think_close_id: int,
        backend: object,
        file_sha256: str,
        byte_mode: str = "raw",
    ):
        self.source_path = source_path
        self.fmt = fmt
        self.vocab_size = int(vocab_size)
        self.base_id_to_bytes = base_id_to_bytes
        self.special_id_to_str = special_id_to_str
        self.special_ids = sorted(special_id_to_str.keys())
        self.id_to_str = id_to_str
        self.str_to_id = str_to_id
        self.think_open_id = int(think_open_id)
        self.think_close_id = int(think_close_id)
        self._backend = backend
        self.file_sha256 = file_sha256
        self.byte_mode = byte_mode

        # Build id_to_bytes covering both base and special tokens (for sentinels & DAWG)
        self.id_to_bytes: dict[int, bytes] = dict(base_id_to_bytes)
        for sid, sstr in special_id_to_str.items():
            if sid not in self.id_to_bytes:
                self.id_to_bytes[sid] = sstr.encode("utf-8")

        # Map each special token ID into universal 288-primitive slot (256..287)
        self.special_to_universal_prim: dict[int, int] = {}
        for sid, sstr in special_id_to_str.items():
            slot = CANONICAL_CONTROL_SLOTS.get(sstr)
            if slot is not None:
                self.special_to_universal_prim[sid] = slot

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        fmt: Optional[str] = None,
        tokenizer_config_path: Optional[str | Path] = None,
        vocab_size: Optional[int] = None,
        pat_str: Optional[str] = None,
    ) -> "TokenizerAdapter":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {p}")
        if fmt is None:
            if p.name == "tekken.json":
                fmt = "mistral_tekken"
            elif p.name.endswith(".model"):
                fmt = "tiktoken_model"
            else:
                fmt = "hf_tokenizer_json"

        sha256 = hashlib.sha256(p.read_bytes()).hexdigest()
        if fmt == "hf_tokenizer_json":
            return cls._from_hf_tokenizer_json(p, sha256, vocab_size=vocab_size)
        if fmt == "mistral_tekken":
            return cls._from_mistral_tekken(p, sha256, vocab_size=vocab_size)
        if fmt == "tiktoken_model":
            return cls._from_tiktoken_model(
                p,
                sha256,
                tokenizer_config_path=tokenizer_config_path,
                vocab_size=vocab_size,
                pat_str=pat_str,
            )
        raise ValueError(f"Unsupported tokenizer format: {fmt!r}")

    @classmethod
    def _from_hf_tokenizer_json(
        cls, p: Path, sha256: str, *, vocab_size: Optional[int] = None
    ) -> "TokenizerAdapter":
        from tokenizers import Tokenizer

        data = json.loads(p.read_text(encoding="utf-8"))
        byte_mode = _detect_hf_byte_mode(data)
        hf_tok = Tokenizer.from_file(str(p))

        vocab: dict[str, int] = data["model"]["vocab"]
        added = data.get("added_tokens", [])
        added_map: dict[int, str] = {int(a["id"]): str(a.get("content", "")) for a in added}
        base_id_to_bytes: dict[int, bytes] = {}
        id_to_str: dict[int, str] = {}
        str_to_id: dict[str, int] = {}
        max_id = 0

        for tok_str, tid_raw in vocab.items():
            tid = int(tid_raw)
            if tid > max_id:
                max_id = tid
            if tid in added_map:
                continue
            raw = _token_str_to_bytes(tok_str, byte_mode)
            base_id_to_bytes[tid] = raw
            disp = raw.decode("utf-8", errors="replace")
            id_to_str[tid] = disp
            if disp not in str_to_id:
                str_to_id[disp] = tid

        special_id_to_str: dict[int, str] = {}
        for tid, content in sorted(added_map.items()):
            if tid > max_id:
                max_id = tid
            special_id_to_str[tid] = content
            id_to_str[tid] = content
            str_to_id[content] = tid

        # Detect model thinking open/close markers
        t_open, t_close = -1, -1
        for cand_o, cand_c in (("<think>", "</think>"), ("[THINK]", "[/THINK]"), ("<|thought|>", "<|/thought|>")):
            if cand_o in str_to_id and cand_c in str_to_id:
                t_open = int(str_to_id[cand_o])
                t_close = int(str_to_id[cand_c])
                break

        if vocab_size is None:
            vocab_size = max(max_id + 1, 248320 if 240000 <= max_id < 248320 else max_id + 1)

        return cls(
            source_path=p,
            fmt="hf_tokenizer_json",
            vocab_size=vocab_size,
            base_id_to_bytes=base_id_to_bytes,
            special_id_to_str=special_id_to_str,
            id_to_str=id_to_str,
            str_to_id=str_to_id,
            think_open_id=t_open,
            think_close_id=t_close,
            backend=hf_tok,
            file_sha256=sha256,
            byte_mode=byte_mode,
        )

    @classmethod
    def _from_mistral_tekken(
        cls, p: Path, sha256: str, *, vocab_size: Optional[int] = None
    ) -> "TokenizerAdapter":
        import tiktoken

        data = json.loads(p.read_text(encoding="utf-8"))
        cfg = data["config"]
        num_special = int(cfg["default_num_special_tokens"])
        default_vs = int(cfg["default_vocab_size"])
        pattern = str(cfg["pattern"])

        special_id_to_str: dict[int, str] = {}
        special_str_to_id: dict[str, int] = {}
        id_to_str: dict[int, str] = {}
        str_to_id: dict[str, int] = {}
        for sp in data.get("special_tokens", []):
            sid = int(sp["rank"])
            sstr = str(sp["token_str"])
            special_id_to_str[sid] = sstr
            special_str_to_id[sstr] = sid
            id_to_str[sid] = sstr
            str_to_id[sstr] = sid

        # Real non-placeholder control tokens for regex splitting during encode()
        real_specials = [s for s in special_str_to_id if not s.startswith("<SPECIAL_")]
        real_specials.sort(key=len, reverse=True)
        special_regex = re.compile("|".join(re.escape(s) for s in real_specials)) if real_specials else None

        n_bpe_max = max(0, default_vs - num_special)
        mergeable_ranks: dict[bytes, int] = {}
        base_id_to_bytes: dict[int, bytes] = {}
        for entry in data.get("vocab", []):
            rank = int(entry["rank"])
            if rank >= n_bpe_max:
                continue
            raw = base64.b64decode(entry["token_bytes"])
            # Guard against rare duplicate byte keys in tekken files
            if raw not in mergeable_ranks:
                mergeable_ranks[raw] = rank
            tid = rank + num_special
            base_id_to_bytes[tid] = raw
            disp = raw.decode("utf-8", errors="replace")
            id_to_str[tid] = disp
            if disp not in str_to_id:
                str_to_id[disp] = tid

        enc = tiktoken.Encoding(
            name=f"tekken_{cfg.get('version', 'v15')}",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens={},
        )
        backend = _TekkenBackend(
            enc=enc,
            num_special=num_special,
            special_str_to_id=special_str_to_id,
            special_id_to_str=special_id_to_str,
            special_regex=special_regex,
            id_to_bytes=base_id_to_bytes,
        )

        t_open, t_close = -1, -1
        for cand_o, cand_c in (("[THINK]", "[/THINK]"), ("<think>", "</think>")):
            if cand_o in special_str_to_id and cand_c in special_str_to_id:
                t_open = special_str_to_id[cand_o]
                t_close = special_str_to_id[cand_c]
                break

        max_id = max(default_vs - 1, max(base_id_to_bytes.keys(), default=0))
        vs = vocab_size if vocab_size is not None else (max_id + 1)
        return cls(
            source_path=p,
            fmt="mistral_tekken",
            vocab_size=vs,
            base_id_to_bytes=base_id_to_bytes,
            special_id_to_str=special_id_to_str,
            id_to_str=id_to_str,
            str_to_id=str_to_id,
            think_open_id=t_open,
            think_close_id=t_close,
            backend=backend,
            file_sha256=sha256,
            byte_mode="raw_bytes",
        )

    @classmethod
    def _from_tiktoken_model(
        cls,
        p: Path,
        sha256: str,
        *,
        tokenizer_config_path: Optional[str | Path] = None,
        vocab_size: Optional[int] = None,
        pat_str: Optional[str] = None,
    ) -> "TokenizerAdapter":
        import tiktoken

        from .models import KIMI_K3_PAT_STR

        mergeable_ranks: dict[bytes, int] = {}
        base_id_to_bytes: dict[int, bytes] = {}
        id_to_str: dict[int, str] = {}
        str_to_id: dict[str, int] = {}
        max_id = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            b64, rank_s = line.split()
            raw = base64.b64decode(b64)
            rank = int(rank_s)
            if rank > max_id:
                max_id = rank
            mergeable_ranks[raw] = rank
            base_id_to_bytes[rank] = raw
            disp = raw.decode("utf-8", errors="replace")
            id_to_str[rank] = disp
            if disp not in str_to_id:
                str_to_id[disp] = rank

        cfg_p = Path(tokenizer_config_path) if tokenizer_config_path else (p.parent / "tokenizer_config.json")
        special_id_to_str: dict[int, str] = {}
        special_tokens: dict[str, int] = {}
        resolved_pat = pat_str
        cfg: dict = {}
        if cfg_p.is_file():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if resolved_pat is None and cfg.get("pretokenize_regex"):
                resolved_pat = str(cfg["pretokenize_regex"])
            for k, v in cfg.get("added_tokens_decoder", {}).items():
                sid = int(k)
                content = str(v["content"]) if isinstance(v, dict) else str(v)
                special_id_to_str[sid] = content
                special_tokens[content] = sid
                id_to_str[sid] = content
                str_to_id[content] = sid
                if sid > max_id:
                    max_id = sid

        if resolved_pat is None:
            if cfg.get("tokenizer_class") == "TikTokenTokenizer":
                resolved_pat = KIMI_K3_PAT_STR
            else:
                resolved_pat = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

        if vocab_size is not None and vocab_size > len(mergeable_ranks):
            for i in range(len(mergeable_ranks), vocab_size):
                if i not in special_id_to_str:
                    content = f"<|reserved_token_{i}|>"
                    special_id_to_str[i] = content
                    special_tokens[content] = i
                    id_to_str[i] = content
                    str_to_id[content] = i
            max_id = max(max_id, vocab_size - 1)

        enc = tiktoken.Encoding(
            name=p.stem,
            pat_str=resolved_pat,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        t_open, t_close = -1, -1
        for cand_o, cand_c in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
            if cand_o in special_tokens and cand_c in special_tokens:
                t_open = special_tokens[cand_o]
                t_close = special_tokens[cand_c]
                break

        vs = vocab_size if vocab_size is not None else (max_id + 1)
        return cls(
            source_path=p,
            fmt="tiktoken_model",
            vocab_size=vs,
            base_id_to_bytes=base_id_to_bytes,
            special_id_to_str=special_id_to_str,
            id_to_str=id_to_str,
            str_to_id=str_to_id,
            think_open_id=t_open,
            think_close_id=t_close,
            backend=enc,
            file_sha256=sha256,
            byte_mode="raw_bytes",
        )

    def encode(self, text: str) -> list[int]:
        if self.fmt == "hf_tokenizer_json":
            return list(self._backend.encode(text, add_special_tokens=False).ids)
        if self.fmt == "mistral_tekken":
            return self._backend.encode(text)
        return list(self._backend.encode(text, allowed_special="all"))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        if self.fmt == "hf_tokenizer_json":
            return self._backend.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)
        if self.fmt == "mistral_tekken":
            return self._backend.decode(ids, skip_special=skip_special_tokens)
        return self._backend.decode([int(i) for i in ids])

    def lookup_bytes(self, token_id: int) -> Optional[bytes]:
        return self.id_to_bytes.get(int(token_id))

    def compute_sentinels(self, n: int = NB_NUM_SENTINELS) -> list[tuple[int, int, int]]:
        """Pick up to `n` deterministic (token_id, byte_len, fnv1a_64) sentinels spanning words,
        punctuation, whitespace, digits, code keywords, and special tokens."""
        candidates = [
            " ", "\n", "    ", "def", "return", "for", "function", "class",
            "{", "}", "(", ")", ":", ",", ".", "0", "1", "the", " the", " and",
            "<think>", "</think>", "[THINK]", "[/THINK]", "<s>", "</s>", "<|im_end|>",
        ]
        chosen: list[int] = []
        seen: set[int] = set()
        for s in candidates:
            tid = self.str_to_id.get(s)
            if tid is not None and tid not in seen and tid in self.id_to_bytes:
                chosen.append(int(tid))
                seen.add(int(tid))
                if len(chosen) >= n:
                    break
        # Fill remaining slots from stratified base IDs
        if len(chosen) < n and self.base_id_to_bytes:
            keys = sorted(self.base_id_to_bytes.keys())
            step = max(1, len(keys) // max(1, n))
            for tid in keys[::step]:
                if tid not in seen:
                    chosen.append(tid)
                    seen.add(tid)
                    if len(chosen) >= n:
                        break
        out: list[tuple[int, int, int]] = []
        for tid in chosen[:n]:
            b = self.id_to_bytes[tid]
            out.append((int(tid), len(b), fnv1a_64(b)))
        return out
