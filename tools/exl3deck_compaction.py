#!/usr/bin/env python3
"""
exl3deck_compaction.py — Prefix-Preserving Sticky Sawtooth Context Compaction
for Steam Deck OLED (12 GiB Unified Memory) & IK2PFX03 Block-Merkle Prefix Cache.

Adapted from shifter-780m's compaction architecture with zero external dependencies
(Python 3.9+ standard library only):
  1. Logical Turn + Atomic ToolCycle segmentation (never orphans tool_calls / tool results).
  2. Sticky Sawtooth Watermarks (compact_start=12288, compact_target=8192, protect_tail=4096):
     freezes the compacted prefix across turns so IK2PFX03 Block-Merkle KV cache stays hot
     instead of busting on every turn like a naive sliding window.
  3. Deterministic extract_tool_evidence() (file paths, line numbers, exit codes, errors,
     symbols) with zero extra LLM calls.
  4. Branch-edit truncation safety (checks system prompt + exact unit-boundary fingerprints).
  5. Linux /proc/meminfo MemAvailable guard (monotonically tightens watermarks under pressure).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_COMPACT_START = 12288
DEFAULT_COMPACT_TARGET = 8192
DEFAULT_PROTECT_TAIL = 4096
DEFAULT_LOW_MEM_MIB = 1536


def estimate_tokens(text: str) -> int:
    """Fast, deterministic CJK-aware token estimate (~3.6 ASCII chars/tok, ~1.5 tok/non-ASCII char)."""
    if not text:
        return 0
    ascii_n = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_n = len(text) - ascii_n
    toks = ((ascii_n * 10 + 35) // 36 if ascii_n else 0) + ((non_ascii_n * 3 + 1) // 2 if non_ascii_n else 0)
    return max(1, toks)


def extract_image_urls(msg: Dict[str, Any]) -> List[str]:
    """Extract OpenAI `image_url` / `input_image` URIs from multipart message content."""
    content = msg.get("content")
    if not isinstance(content, list):
        return []
    urls: List[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype in ("image_url", "input_image", "image") or "image_url" in item:
            iu = item.get("image_url")
            if isinstance(iu, dict) and isinstance(iu.get("url"), str) and iu["url"]:
                urls.append(iu["url"])
            elif isinstance(iu, str) and iu:
                urls.append(iu)
    return urls


def message_text(msg: Dict[str, Any]) -> str:
    """Flatten OpenAI message content (str or list of content parts) to text, preserving image placeholders."""
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                itype = item.get("type")
                if itype == "text":
                    parts.append(str(item.get("text", "")))
                elif itype in ("image_url", "input_image", "image") or "image_url" in item:
                    parts.append("<|content_image|><|unused_200054|><|end_message|>")
                elif "text" in item:
                    parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content) if content is not None else ""


def estimate_message_tokens(msg: Dict[str, Any]) -> int:
    """Estimate token count for a single OpenAI chat message including tool calls."""
    total = 6
    total += estimate_tokens(message_text(msg))
    if msg.get("reasoning_content"):
        total += estimate_tokens(str(msg["reasoning_content"]))
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list):
        for tc in tcs:
            raw_fn = tc.get("function") if isinstance(tc, dict) else None
            fn = raw_fn if isinstance(raw_fn, dict) else {}
            total += 8 + estimate_tokens(str(fn.get("name", "")))
            total += estimate_tokens(str(fn.get("arguments", "")))
    if msg.get("name"):
        total += estimate_tokens(str(msg["name"]))
    return total


def message_fingerprint(msg: Dict[str, Any]) -> str:
    """Stable SHA-256 hex digest of a message for branch-edit & prefix-reuse tracking."""
    canonical = {
        "role": msg.get("role", ""),
        "name": msg.get("name", ""),
        "tool_call_id": msg.get("tool_call_id", ""),
        "content": message_text(msg),
        "reasoning_content": str(msg.get("reasoning_content") or ""),
        "tool_calls": msg.get("tool_calls", None),
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def read_mem_available_mib(proc_meminfo_path: str = "/proc/meminfo") -> Optional[int]:
    """Read Linux MemAvailable in MiB from /proc/meminfo; returns None if unavailable."""
    try:
        with open(proc_meminfo_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) // 1024
    except (OSError, ValueError):
        return None
    return None


@dataclass
class LogicalUnit:
    """An indivisible unit of conversation history (single turn or atomic ToolCycle)."""
    kind: str
    messages: List[Dict[str, Any]]
    tokens: int
    start_idx: int
    end_idx: int
    fingerprints: Tuple[str, ...] = field(default_factory=tuple)


def segment_logical_units(messages: Sequence[Dict[str, Any]]) -> List[LogicalUnit]:
    """
    Segment an OpenAI message list into indivisible logical units.

    An assistant message containing a non-empty `tool_calls` list and all immediately
    following `tool` messages are grouped into a single atomic `tool_cycle` unit so
    compaction NEVER splits a tool call from its tool results.
    """
    units: List[LogicalUnit] = []
    n = len(messages)
    i = 0
    while i < n:
        msg = messages[i]
        role = msg.get("role", "")
        tcs = msg.get("tool_calls")
        if role == "assistant" and isinstance(tcs, list) and len(tcs) > 0:
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                j += 1
            group = list(messages[i:j])
            toks = sum(estimate_message_tokens(m) for m in group)
            fps = tuple(message_fingerprint(m) for m in group)
            units.append(LogicalUnit("tool_cycle", group, toks, i, j, fps))
            i = j
        elif role == "tool":
            if units and units[-1].kind in ("assistant", "tool_cycle"):
                prev = units[-1]
                prev.messages.append(msg)
                prev.tokens += estimate_message_tokens(msg)
                prev.end_idx = i + 1
                prev.fingerprints = prev.fingerprints + (message_fingerprint(msg),)
                prev.kind = "tool_cycle"
            else:
                units.append(
                    LogicalUnit(
                        "tool_cycle",
                        [msg],
                        estimate_message_tokens(msg),
                        i,
                        i + 1,
                        (message_fingerprint(msg),),
                    )
                )
            i += 1
        else:
            kind = role if role in ("system", "user", "assistant") else "other"
            units.append(
                LogicalUnit(
                    kind,
                    [msg],
                    estimate_message_tokens(msg),
                    i,
                    i + 1,
                    (message_fingerprint(msg),),
                )
            )
            i += 1
    return units


_PATH_RE = re.compile(
    r"(?:^|[\s'\"(`])((?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+(?::\d+(?::\d+)?)?)"
)
_EXIT_RE = re.compile(r"\b(?:exit(?:ed with)?\s*(?:code|status)?\s*[:=]?\s*(-?\d+)|rc=(-?\d+))", re.I)
_ERR_LINE_RE = re.compile(r"(?i)\b(error|failed|exception|traceback|assertion|segfault|undefined reference)\b")
_SYMBOL_RE = re.compile(r"\b(?:def|class|fn|func|struct|typedef|void|int|uint32_t)\s+([A-Za-z_][A-Za-z0-9_]*)")


def extract_tool_evidence(unit: LogicalUnit, max_chars: int = 420) -> str:
    """Deterministically extract high-signal evidence from a compacted unit without an LLM call."""
    if max_chars <= 0:
        return ""
    lines: List[str] = []
    paths: List[str] = []
    symbols: List[str] = []
    exit_codes: List[str] = []
    errors: List[str] = []
    tool_names: List[str] = []

    for msg in unit.messages:
        role = msg.get("role", "")
        txt = message_text(msg)
        tcs = msg.get("tool_calls")
        if role == "assistant" and isinstance(tcs, list):
            for tc in tcs:
                raw_fn = tc.get("function") if isinstance(tc, dict) else None
                fn = raw_fn if isinstance(raw_fn, dict) else {}
                name = str(fn.get("name", "tool"))
                if name not in tool_names:
                    tool_names.append(name)
                args = str(fn.get("arguments", ""))
                for m in _PATH_RE.finditer(args):
                    p = m.group(1).rstrip(".,;:'\")")
                    if p not in paths:
                        paths.append(p)
        for m in _PATH_RE.finditer(txt):
            p = m.group(1).rstrip(".,;:'\")")
            if p not in paths:
                paths.append(p)
        for m in _EXIT_RE.finditer(txt):
            code = m.group(1) or m.group(2)
            if code is not None and code not in exit_codes:
                exit_codes.append(code)
        for m in _SYMBOL_RE.finditer(txt):
            sym = m.group(1)
            if sym not in symbols:
                symbols.append(sym)
        for raw_line in txt.splitlines():
            s = raw_line.strip()
            if s and _ERR_LINE_RE.search(s):
                if len(s) > 120:
                    s = s[:117] + "..."
                if s not in errors:
                    errors.append(s)
                if len(errors) >= 2:
                    break

    if unit.kind == "tool_cycle":
        hdr = f"[ToolCycle {', '.join(tool_names[:4]) or 'tool'}]"
        lines.append(hdr)
        if paths:
            lines.append("files=" + ", ".join(paths[:5]))
        if exit_codes:
            lines.append("exit=" + ",".join(exit_codes[:3]))
        if symbols:
            lines.append("syms=" + ", ".join(symbols[:4]))
        if errors:
            lines.append("err=" + " | ".join(errors[:2]))
        if len(lines) == 1:
            tail_txt = message_text(unit.messages[-1]).strip().replace("\n", " ")
            lines.append(tail_txt[:140])
        summary = " ; ".join(lines)
    else:
        role = unit.messages[0].get("role", "msg")
        body = " ".join(message_text(unit.messages[0]).split())
        snippet = body[:180] + ("..." if len(body) > 180 else "")
        extras: List[str] = []
        if paths:
            extras.append("files=" + ",".join(paths[:3]))
        if errors:
            extras.append("err=" + errors[0][:80])
        summary = f"[{role}] {snippet}" + (f" ({'; '.join(extras)})" if extras else "")

    if len(summary) > max_chars:
        if max_chars <= 3:
            return summary[:max_chars]
        summary = summary[: max_chars - 3] + "..."
    return summary


@dataclass
class CompactionConfig:
    compact_start: int = DEFAULT_COMPACT_START
    compact_target: int = DEFAULT_COMPACT_TARGET
    protect_tail: int = DEFAULT_PROTECT_TAIL
    low_mem_mib: int = DEFAULT_LOW_MEM_MIB
    proc_meminfo_path: str = "/proc/meminfo"

    def __post_init__(self) -> None:
        if self.compact_start <= 0:
            raise ValueError("compact_start must be > 0")
        if self.compact_target <= 0 or self.compact_target >= self.compact_start:
            raise ValueError("compact_target must satisfy 0 < compact_target < compact_start")
        if self.protect_tail < 0 or self.protect_tail >= self.compact_target:
            raise ValueError("protect_tail must satisfy 0 <= protect_tail < compact_target")


@dataclass
class CompactionStats:
    compacted: bool = False
    sticky_reused: bool = False
    branch_reset: bool = False
    mem_pressure_active: bool = False
    mem_available_mib: Optional[int] = None
    input_tokens: int = 0
    output_tokens: int = 0
    compacted_units: int = 0
    preserved_tail_units: int = 0


class StickySawtoothCompactor:
    """
    Prefix-preserving sticky sawtooth compactor.

    When input_tokens exceeds `compact_start`, compacts the oldest non-system units
    down to `compact_target` (always keeping the newest `protect_tail` tokens verbatim)
    and caches `(sys_fps, anchor_fps, unit_count, summary_message)`.
    """

    def __init__(self, config: Optional[CompactionConfig] = None) -> None:
        self.config = config or CompactionConfig()
        self._sticky_sys_fps: Optional[Tuple[str, ...]] = None
        self._sticky_anchor_fps: Optional[Tuple[str, ...]] = None
        self._sticky_unit_count: int = 0
        self._sticky_summary_msg: Optional[Dict[str, Any]] = None
        self._total_compactions: int = 0
        self._total_sticky_hits: int = 0
        self._total_branch_resets: int = 0

    def reset(self) -> None:
        self._sticky_sys_fps = None
        self._sticky_anchor_fps = None
        self._sticky_unit_count = 0
        self._sticky_summary_msg = None

    @property
    def telemetry(self) -> Dict[str, int]:
        return {
            "total_compactions": self._total_compactions,
            "total_sticky_hits": self._total_sticky_hits,
            "total_branch_resets": self._total_branch_resets,
            "sticky_active": 1 if self._sticky_summary_msg is not None else 0,
        }

    def _effective_watermarks(self) -> Tuple[int, int, int, bool, Optional[int]]:
        avail = read_mem_available_mib(self.config.proc_meminfo_path)
        start = self.config.compact_start
        target = self.config.compact_target
        protect = self.config.protect_tail
        pressure = False
        if avail is not None and avail < self.config.low_mem_mib:
            pressure = True
            # Monotonically tighten by 33% under SteamOS memory pressure (never raise!)
            start = min(start, max(256, (start * 2) // 3))
            target = min(target, max(128, (target * 2) // 3), max(1, start - 1))
            protect = min(protect, max(0, target // 2))
        return start, target, protect, pressure, avail

    def compact(self, messages: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], CompactionStats]:
        stats = CompactionStats()
        if not messages:
            return [], stats

        start_wm, target_wm, protect_wm, pressure, avail = self._effective_watermarks()
        stats.mem_pressure_active = pressure
        stats.mem_available_mib = avail

        sys_msgs: List[Dict[str, Any]] = []
        rest_start = 0
        while rest_start < len(messages) and messages[rest_start].get("role") == "system":
            sys_msgs.append(messages[rest_start])
            rest_start += 1

        sys_fps = tuple(message_fingerprint(m) for m in sys_msgs)
        sys_tokens = sum(estimate_message_tokens(m) for m in sys_msgs)
        units = segment_logical_units(messages[rest_start:])
        stats.input_tokens = sys_tokens + sum(u.tokens for u in units)

        # 1. Check exact system + unit-boundary anchor equality (prevents silent boundary drops)
        if self._sticky_anchor_fps is not None:
            sys_match = (sys_fps == self._sticky_sys_fps)
            boundary_match = (
                sys_match
                and self._sticky_unit_count <= len(units)
                and tuple(fp for u in units[: self._sticky_unit_count] for fp in u.fingerprints)
                == self._sticky_anchor_fps
            )
            if boundary_match:
                remaining_units = units[self._sticky_unit_count :]
                summary_toks = estimate_message_tokens(self._sticky_summary_msg)  # type: ignore[arg-type]
                projected_toks = sys_tokens + summary_toks + sum(u.tokens for u in remaining_units)
                if projected_toks <= start_wm:
                    out = list(sys_msgs) + [self._sticky_summary_msg]  # type: ignore[list-item]
                    for u in remaining_units:
                        out.extend(u.messages)
                    stats.sticky_reused = True
                    stats.output_tokens = projected_toks
                    stats.compacted_units = self._sticky_unit_count
                    stats.preserved_tail_units = len(remaining_units)
                    self._total_sticky_hits += 1
                    return out, stats
            else:
                self.reset()
                stats.branch_reset = True
                self._total_branch_resets += 1

        # 2. Below upper watermark and no sticky summary active -> pass through verbatim
        if stats.input_tokens <= start_wm:
            stats.output_tokens = stats.input_tokens
            stats.preserved_tail_units = len(units)
            return list(messages), stats

        # 3. Crossed compact_start -> fold oldest units down to target_wm
        tail_tokens = 0
        keep_from = len(units)
        for idx in range(len(units) - 1, -1, -1):
            u_tok = units[idx].tokens
            if keep_from == len(units) or (tail_tokens + u_tok <= protect_wm):
                tail_tokens += u_tok
                keep_from = idx
            else:
                break

        headroom_toks = max(64, start_wm - target_wm)
        max_summary_chars = max(240, min((target_wm // 4) * 3, headroom_toks * 2))
        summary_budget_est = max(64, max_summary_chars // 3)

        fold_count = 0
        running_tokens = stats.input_tokens
        for idx in range(keep_from):
            if running_tokens + summary_budget_est <= target_wm:
                break
            running_tokens -= units[idx].tokens
            fold_count = idx + 1

        if fold_count == 0:
            stats.output_tokens = stats.input_tokens
            stats.preserved_tail_units = len(units)
            return list(messages), stats

        folded_units = units[:fold_count]
        kept_units = units[fold_count:]

        evidence_lines = [extract_tool_evidence(u, max_chars=260) for u in folded_units]
        kept_ev: List[str] = []
        used_chars = 0
        for ln in reversed(evidence_lines):
            if kept_ev and used_chars + len(ln) + 3 > max_summary_chars:
                break
            kept_ev.append(ln)
            used_chars += len(ln) + 3
        kept_ev.reverse()
        omitted = len(evidence_lines) - len(kept_ev)
        header_note = f" (older_omitted={omitted})" if omitted > 0 else ""
        summary_body = (
            f"<compacted_history units=\"{len(folded_units)}\"{header_note}>\n"
            + "\n".join(f"- {ln}" for ln in kept_ev)
            + "\n</compacted_history>"
        )
        summary_msg: Dict[str, Any] = {"role": "system", "content": summary_body}

        self._sticky_sys_fps = sys_fps
        self._sticky_anchor_fps = tuple(fp for u in folded_units for fp in u.fingerprints)
        self._sticky_unit_count = fold_count
        self._sticky_summary_msg = summary_msg
        self._total_compactions += 1

        out = list(sys_msgs) + [summary_msg]
        for u in kept_units:
            out.extend(u.messages)

        stats.compacted = True
        stats.compacted_units = fold_count
        stats.preserved_tail_units = len(kept_units)
        stats.output_tokens = sum(estimate_message_tokens(m) for m in out)
        return out, stats


def naive_sliding_window_compact(
    messages: Sequence[Dict[str, Any]],
    max_tokens: int = DEFAULT_COMPACT_TARGET,
) -> List[Dict[str, Any]]:
    """Baseline naive sliding window (for A/B prefix-reuse benchmarking against StickySawtooth)."""
    if not messages:
        return []
    sys_msgs = []
    idx = 0
    while idx < len(messages) and messages[idx].get("role") == "system":
        sys_msgs.append(messages[idx])
        idx += 1
    units = segment_logical_units(messages[idx:])
    budget = max(256, max_tokens - sum(estimate_message_tokens(m) for m in sys_msgs))
    kept: List[LogicalUnit] = []
    used = 0
    for u in reversed(units):
        if not kept or used + u.tokens <= budget:
            kept.append(u)
            used += u.tokens
        else:
            break
    kept.reverse()
    out = list(sys_msgs)
    for u in kept:
        out.extend(u.messages)
    return out


def compute_prefix_reuse_ratio(
    prev_messages: Sequence[Dict[str, Any]],
    curr_messages: Sequence[Dict[str, Any]],
) -> float:
    """Fraction of `curr_messages` tokens matching `prev_messages` identically from index 0."""
    if not curr_messages:
        return 0.0
    total_toks = sum(estimate_message_tokens(m) for m in curr_messages)
    if total_toks == 0:
        return 0.0
    matched_toks = 0
    for pm, cm in zip(prev_messages, curr_messages):
        if message_fingerprint(pm) == message_fingerprint(cm):
            matched_toks += estimate_message_tokens(cm)
        else:
            break
    return matched_toks / float(total_toks)


class PressureBand:
    """Hysteretic 3-band SteamOS unified-memory pressure levels (Wave-5.5)."""
    NORMAL = 0    # MemAvailable >= low_mem_mib + 256 -> 1.00x watermarks
    TIGHT = 1     # MemAvailable <  low_mem_mib       -> 0.67x watermarks
    CRITICAL = 2  # MemAvailable <  5/8 * low_mem_mib -> 0.45x watermarks


def update_pressure_band(current_band: int, avail_mib: Optional[int], low_mib: int = DEFAULT_LOW_MEM_MIB) -> int:
    """Hysteretic 3-band SteamOS memory pressure state machine (zero boundary oscillation)."""
    if avail_mib is None or low_mib <= 0:
        return PressureBand.NORMAL
    crit_mib = max(512, (low_mib * 5) // 8)
    if avail_mib < crit_mib:
        return PressureBand.CRITICAL
    if current_band == PressureBand.CRITICAL and avail_mib < crit_mib + 320:
        return PressureBand.CRITICAL
    if avail_mib < low_mib:
        return PressureBand.TIGHT
    if current_band >= PressureBand.TIGHT and avail_mib < low_mib + 256:
        return PressureBand.TIGHT
    return PressureBand.NORMAL


@dataclass
class CompactionEpoch:
    unit_count: int
    anchor_fps: Tuple[str, ...]
    checkpoint_msgs: List[Dict[str, Any]]
    evidence_lines: List[str]


class LSMSawtoothCompactor:
    """
    Wave-5.5 2-Level Log-Structured Merge (LSM) Sticky Sawtooth Compactor:
      - Preserves strict ChatML role alternation (system -> user -> assistant -> user...)
        by aligning fold boundaries so kept_units[0] is a `user` turn and emitting
        each epoch as a 2-message `[user_checkpoint, assistant_ack]` pair after sys_msgs.
      - Chains up to `max_l0_epochs = 3` byte-frozen L0 epochs before merging into L1,
        keeping 90%+ of resident GTT / IK2PFX03 KV prefixes hot even across compaction cliffs.
      - Uses hysteretic 3-band /proc/meminfo pressure scaling.
    """

    def __init__(self, config: Optional[CompactionConfig] = None, max_l0_epochs: int = 3) -> None:
        self.config = config or CompactionConfig()
        self.max_l0_epochs = max(1, int(max_l0_epochs))
        self._pressure_band: int = PressureBand.NORMAL
        self._sys_fps: Optional[Tuple[str, ...]] = None
        self._epochs: List[CompactionEpoch] = []
        self._total_compactions: int = 0
        self._total_sticky_hits: int = 0
        self._total_epoch_appends: int = 0
        self._total_branch_resets: int = 0

    def reset(self) -> None:
        self._sys_fps = None
        self._epochs.clear()

    def clone(self) -> "LSMSawtoothCompactor":
        c = LSMSawtoothCompactor(self.config, self.max_l0_epochs)
        c._pressure_band = self._pressure_band
        c._sys_fps = self._sys_fps
        c._epochs = [
            CompactionEpoch(e.unit_count, e.anchor_fps, list(e.checkpoint_msgs), list(e.evidence_lines))
            for e in self._epochs
        ]
        return c

    @property
    def telemetry(self) -> Dict[str, int]:
        return {
            "total_compactions": self._total_compactions,
            "total_sticky_hits": self._total_sticky_hits,
            "total_epoch_appends": self._total_epoch_appends,
            "total_branch_resets": self._total_branch_resets,
            "active_epochs": len(self._epochs),
            "pressure_band": self._pressure_band,
        }

    def _effective_watermarks(self) -> Tuple[int, int, int, bool, Optional[int]]:
        avail = read_mem_available_mib(self.config.proc_meminfo_path)
        self._pressure_band = update_pressure_band(self._pressure_band, avail, self.config.low_mem_mib)
        start = self.config.compact_start
        target = self.config.compact_target
        protect = self.config.protect_tail
        if self._pressure_band == PressureBand.TIGHT:
            start = max(256, (start * 2) // 3)
            target = min(max(128, (target * 2) // 3), start - 1)
            protect = min(protect, target // 2)
        elif self._pressure_band == PressureBand.CRITICAL:
            start = max(256, (start * 9) // 20)
            target = min(max(128, (target * 9) // 20), start - 1)
            protect = min(protect, target // 2)
        return start, target, protect, (self._pressure_band > PressureBand.NORMAL), avail

    @staticmethod
    def _build_checkpoint_pair(epoch_idx: int, unit_span: int, ev_lines: List[str], max_chars: int) -> List[Dict[str, Any]]:
        kept: List[str] = []
        used = 0
        for ln in reversed(ev_lines):
            if kept and used + len(ln) + 3 > max_chars:
                break
            kept.append(ln)
            used += len(ln) + 3
        kept.reverse()
        omitted = len(ev_lines) - len(kept)
        note = f' older_omitted="{omitted}"' if omitted > 0 else ""
        body = (
            f'<compacted_history epoch="{epoch_idx}" units="{unit_span}"{note}>\n'
            + "\n".join(f"- {ln}" for ln in kept)
            + "\n</compacted_history>"
        )
        return [
            {"role": "user", "content": body},
            {"role": "assistant", "content": f"Checkpoint {epoch_idx} indexed."},
        ]

    def compact(self, messages: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], CompactionStats]:
        stats = CompactionStats()
        if not messages:
            return [], stats

        start_wm, target_wm, protect_wm, pressure, avail = self._effective_watermarks()
        stats.mem_pressure_active = pressure
        stats.mem_available_mib = avail

        sys_msgs: List[Dict[str, Any]] = []
        rest_start = 0
        while rest_start < len(messages) and messages[rest_start].get("role") == "system":
            sys_msgs.append(messages[rest_start])
            rest_start += 1

        sys_fps = tuple(message_fingerprint(m) for m in sys_msgs)
        sys_tokens = sum(estimate_message_tokens(m) for m in sys_msgs)
        units = segment_logical_units(messages[rest_start:])
        stats.input_tokens = sys_tokens + sum(u.tokens for u in units)

        if self._epochs:
            if sys_fps != self._sys_fps:
                self.reset()
                stats.branch_reset = True
                self._total_branch_resets += 1
            else:
                valid_epochs = 0
                prev_end = 0
                for ep in self._epochs:
                    if ep.unit_count <= len(units):
                        seg_fps = tuple(fp for u in units[prev_end:ep.unit_count] for fp in u.fingerprints)
                        if seg_fps == ep.anchor_fps:
                            valid_epochs += 1
                            prev_end = ep.unit_count
                            continue
                    break
                if valid_epochs < len(self._epochs):
                    del self._epochs[valid_epochs:]
                    stats.branch_reset = True
                    self._total_branch_resets += 1

        folded_so_far = self._epochs[-1].unit_count if self._epochs else 0
        ckpt_msgs = [m for ep in self._epochs for m in ep.checkpoint_msgs]
        ckpt_toks = sum(estimate_message_tokens(m) for m in ckpt_msgs)
        rem_units = units[folded_so_far:]
        projected_toks = sys_tokens + ckpt_toks + sum(u.tokens for u in rem_units)

        if self._epochs and projected_toks <= start_wm:
            out = list(sys_msgs) + ckpt_msgs
            for u in rem_units:
                out.extend(u.messages)
            stats.sticky_reused = True
            stats.compacted_units = folded_so_far
            stats.preserved_tail_units = len(rem_units)
            stats.output_tokens = projected_toks
            self._total_sticky_hits += 1
            return out, stats

        if not self._epochs and stats.input_tokens <= start_wm:
            stats.output_tokens = stats.input_tokens
            stats.preserved_tail_units = len(units)
            return list(messages), stats

        tail_tokens = 0
        keep_from = len(units)
        for idx in range(len(units) - 1, folded_so_far - 1, -1):
            u_tok = units[idx].tokens
            if keep_from == len(units) or (tail_tokens + u_tok <= protect_wm):
                tail_tokens += u_tok
                keep_from = idx
            else:
                break

        max_summary_chars = max(240, min((target_wm // 4) * 3, max(64, start_wm - target_wm) * 2))
        est_new_ckpt_toks = max(72, max_summary_chars // 3)

        can_append_l0 = (0 < len(self._epochs) < self.max_l0_epochs)
        base_fold = folded_so_far if can_append_l0 else 0
        running = projected_toks if can_append_l0 else stats.input_tokens

        new_fold_end = base_fold
        for idx in range(base_fold, keep_from):
            if running + est_new_ckpt_toks <= target_wm:
                break
            running -= units[idx].tokens
            new_fold_end = idx + 1

        # Strict ChatML role-alternation guard: align kept_units[0] onto a `user` turn when possible
        aligned_end = new_fold_end
        while aligned_end < keep_from and units[aligned_end].kind != "user":
            aligned_end += 1
        if aligned_end < len(units) and units[aligned_end].kind == "user":
            new_fold_end = aligned_end

        if not can_append_l0 and self._epochs and new_fold_end == 0 and folded_so_far > 0 and keep_from >= folded_so_far:
            # At max_l0_epochs with valid folded epochs, merge existing L0 epochs into a single compact L1 epoch.
            new_fold_end = folded_so_far

        if new_fold_end <= base_fold:
            # Preserve existing valid checkpoints instead of dropping them & un-compacting history!
            keep_idx = folded_so_far if self._epochs else base_fold
            out = list(sys_msgs) + (list(ckpt_msgs) if self._epochs else [])
            for u in units[keep_idx:]:
                out.extend(u.messages)
            stats.sticky_reused = bool(self._epochs)
            stats.output_tokens = sum(estimate_message_tokens(m) for m in out)
            stats.preserved_tail_units = len(units) - keep_idx
            return out, stats

        self._sys_fps = sys_fps
        if can_append_l0:
            delta_units = units[base_fold:new_fold_end]
            ev_lines = [extract_tool_evidence(u, max_chars=240) for u in delta_units]
            pair = self._build_checkpoint_pair(len(self._epochs), len(delta_units), ev_lines, max_summary_chars // 2)
            self._epochs.append(
                CompactionEpoch(
                    unit_count=new_fold_end,
                    anchor_fps=tuple(fp for u in delta_units for fp in u.fingerprints),
                    checkpoint_msgs=pair,
                    evidence_lines=ev_lines,
                )
            )
            self._total_epoch_appends += 1
        else:
            all_folded = units[:new_fold_end]
            ev_lines = [extract_tool_evidence(u, max_chars=240) for u in all_folded]
            pair = self._build_checkpoint_pair(0, len(all_folded), ev_lines, max_summary_chars)
            self._epochs = [
                CompactionEpoch(
                    unit_count=new_fold_end,
                    anchor_fps=tuple(fp for u in all_folded for fp in u.fingerprints),
                    checkpoint_msgs=pair,
                    evidence_lines=ev_lines,
                )
            ]

        self._total_compactions += 1
        final_ckpts = [m for ep in self._epochs for m in ep.checkpoint_msgs]
        out = list(sys_msgs) + final_ckpts
        for u in units[new_fold_end:]:
            out.extend(u.messages)

        stats.compacted = True
        stats.compacted_units = new_fold_end
        stats.preserved_tail_units = len(units) - new_fold_end
        stats.output_tokens = sum(estimate_message_tokens(m) for m in out)
        return out, stats


class SawtoothSessionForest:
    """LRU multi-session compactor manager so parallel IDE tabs/subagents never clobber anchors."""

    def __init__(self, config: Optional[CompactionConfig] = None, max_sessions: int = 8) -> None:
        from collections import OrderedDict
        self.config = config or CompactionConfig()
        self.max_sessions = max(1, int(max_sessions))
        self._sessions: "OrderedDict[str, LSMSawtoothCompactor]" = OrderedDict()

    def _derive_key(self, body: Dict[str, Any], messages: Sequence[Dict[str, Any]]) -> str:
        meta = body.get("metadata")
        explicit = body.get("session_id") or (meta.get("session_id") if isinstance(meta, dict) else None)
        if explicit:
            return f"sid:{explicit}"
        anchor_msgs: List[Dict[str, Any]] = []
        for m in messages:
            if m.get("role") == "system":
                anchor_msgs.append(m)
            else:
                anchor_msgs.append(m)
                break
        fps = [message_fingerprint(m) for m in anchor_msgs]
        return "auto:" + ":".join(fps)

    def get_or_create(self, body: Dict[str, Any], messages: Sequence[Dict[str, Any]]) -> LSMSawtoothCompactor:
        key = self._derive_key(body, messages)
        if key in self._sessions:
            self._sessions.move_to_end(key)
            return self._sessions[key]
        comp = LSMSawtoothCompactor(self.config)
        self._sessions[key] = comp
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
        return comp
