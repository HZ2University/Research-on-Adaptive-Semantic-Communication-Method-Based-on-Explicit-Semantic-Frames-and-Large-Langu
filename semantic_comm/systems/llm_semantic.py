"""
LLM-based semantic communication — triple-style semantic frame.

References: Knowledge Graph-Enhanced Semantic Communication (arXiv 2024)
     "Semantic Communication: A Survey of Its Theoretical Foundations" (2024)

Architecture comparison
─────────────────────────────────────────────────────────
Traditional: text ──(UTF-8 bits)──► LDPC+BPSK+AWGN（BP 软译码）──► bits ──► text
             Full bitstream; errors reduced by coding; no semantics.

DL semantic: text ──(Transformer encoder)──► signal ──► AWGN
           ──► (Transformer decoder) ──► text
             End-to-end trained, channel-aware, needs substantial data/training.

LLM semantic (this repo):
  TX : … ──► compact ──► **整帧二进制五槽（magic SCv2 + u16 长度 × UTF‑8，无物理 ``|``）(+CRC32)**
       （旧版兼容仍可按 UTF‑8 ``pipe`` 解码；逐槽模式不变）
  RX front-end (lexical, no autoregressive LM):
       noisy slots ──► alpha normalisation ──► Levenshtein funnel within length buckets
       ──► Top-k spell candidates ──► SBERT (MiniLM) cosine rerank
           (precomputed word rows if no neighbor context; contextual phrases if siblings exist)
       ──► repaired pipe-compact frame
  RX back-end (sentence): TransformersReconstructor or RuleBasedReconstructor
       ──► fluent English (grammar / paraphrase). A cleaner front-end reduces load on this stage.

SemanticFrame · on-wire compact (positional, **exactly five** ``|`` fields)
─────────────────────────────────────────────────────────
1) intent — speech‑act ONLY: alert | request | state | action | info (never the main verb)
2) subject — nominal who/what (may be ``*`` = empty / implicit)
3) verb — ONE main lexical verb/predicate lemma (may be ``*``)
4) obj — object / theme of that verb (may be ``*``)
5) modifiers — semicolon-separated adjuncts ``time | place | manner`` (may be ``*`` if none)

Example: ``the patient needs immediate attention``
  → ``alert|patient|needs|attention|immediate``

Example: ``please send the report by friday`` (correct slotting)
  → ``request|*|send|report|by friday``  (implicit subject → ``*``)

**Older variable-length payloads are normalized** on RX by merging extra ``|``
segments into field 5 and mapping bogus intent tokens (e.g. ``report``, ``send``)
to proper speech‑acts — see ``wire_fields_loose``.

Why it helps under noise:
  1) Front-end disambiguates corrupted slots (spell Top-k + semantic similarity) before frame parse.
  2) Back-end LM only needs to realise syntax from a cleaner slot vector → more consistent outputs.
  3) End-to-end metrics (SBERT, BERTScore) reward meaning preservation, not verbatim match.
"""
import json
import os
import re
import sys
import zlib

import numpy as np
from dataclasses import dataclass, field, asdict

_semantic_pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _semantic_pkg_root not in sys.path:
    sys.path.insert(0, _semantic_pkg_root)
import config as _semantic_cfg


_KNOWN_INTENTS = frozenset({"info", "alert", "request", "state", "action"})
_WIRE_EMPTY = "*"

# Tokens often hallucinated into "intent"; should be predications or objects instead.
_VERB_TYPED_AS_INTENT = frozenset(
    {"report", "send", "tell", "give", "take", "notify", "inform", "ask", "say"}
)

# 严格 slot 修订：介词/冠词/连词不允许直接占据 verb 槽位；遇到则尝试从 subject 抽真动词。
_NON_VERB_HEADS = frozenset(
    {
        "in", "on", "at", "to", "of", "for", "with", "by", "from",
        "into", "onto", "the", "a", "an", "and", "or", "but",
        "as", "is", "be", "been", "are", "was", "were",
    }
)
# 短语动词常见小品词，组合成 "turn off / switch off / shut off / pick up / set up …"
_PHRASAL_VERB_PARTICLES = frozenset(
    {"off", "on", "out", "up", "down", "over", "away", "in", "back", "through", "around"}
)
# 高频动词（用于在 subject/源文本中识别真正的谓词头）
_COMMON_VERB_HEADS = frozenset(
    """
    turn switch shut pick set put take give send call confirm
    schedule reschedule arrive depart deploy restore contain
    delay close open expect operate establish require drop
    notify inform alert warn report send tell remind request
    store back up record write read display show present
    update flush reset reboot restart enable disable activate deactivate
    block unblock allow deny accept reject approve cancel terminate
    rescue evacuate help fix repair maintain monitor
    rain freeze melt cool heat warn cool reduce raise lower
    sweep drive run walk move come go arrive depart stop start
    """.split()
)


# ─────────────────────────────────────────────
# 显存/速度权衡：True 时 Qwen 全程 CPU（由 experiment --llm-cpu / --time-for-space 设置）
# ─────────────────────────────────────────────
LLM_FORCE_CPU: bool = False


def set_llm_force_cpu(flag: bool) -> None:
    global LLM_FORCE_CPU
    LLM_FORCE_CPU = bool(flag)


def _sanitize_lemma(text: object) -> str:
    """Strip characters forbidden on the wire."""
    if text is None:
        return ""
    t = str(text).replace("|", " ").replace(";", " ").replace("*", " ").replace("\n", " ")
    return " ".join(t.split()).strip()


def _encode_modifier_cell(mods: object) -> str:
    if mods is None:
        lst = []
    elif isinstance(mods, str):
        lst = [_sanitize_lemma(x) for x in mods.replace(";", " ").replace("|", " ").split()]
    else:
        lst = [_sanitize_lemma(str(m)) for m in mods]
    lst = [x for x in lst if x]
    return _WIRE_EMPTY if not lst else ";".join(lst)


def _from_wire_segment(seg: str) -> str:
    s = _sanitize_lemma(seg)
    return "" if not s or s == _WIRE_EMPTY else s


def _coerce_intent_label(raw: str) -> str:
    """Map free-text intents into closed speech-act vocabulary."""
    x = _sanitize_lemma(raw).lower()
    if not x or x == _WIRE_EMPTY:
        return "info"
    if x in _KNOWN_INTENTS:
        return x
    synonyms = {"warning": "alert", "alarm": "alert", "order": "request", "ask": "request"}
    if x in synonyms:
        return synonyms[x]
    if x in _VERB_TYPED_AS_INTENT:
        return "request"
    return "info"


def wire_fields_loose(compactish: str) -> list[str]:
    """
    Normalize transmitter / corrupted payloads to **exactly five** ``|`` segments.

    * Segments 2–5 may legitimately equal ``{WE}``.
    * Field 5 encodes adjuncts separated by ';' (pipes inside tail are upgraded to ';').
    """
    s = (compactish or "").strip().lower()
    if not s:
        return ["info", _WIRE_EMPTY, _WIRE_EMPTY, _WIRE_EMPTY, _WIRE_EMPTY]
    # Common pipe substitutions from the channel OCR / errors
    for bad, good in (("¦", "|"), ("∣", "|"), ("｜", "|")):
        s = s.replace(bad, good)
    if "|" in s:
        parts = [p.strip() for p in s.split("|", 4)]
        while len(parts) < 5:
            parts.append(_WIRE_EMPTY)
        parts = parts[:5]
        parts[4] = parts[4].replace("|", ";").strip()
        return parts
    toks = [t.strip() for t in s.split() if t.strip()]
    if not toks:
        return ["info", _WIRE_EMPTY, _WIRE_EMPTY, _WIRE_EMPTY, _WIRE_EMPTY]
    it = _coerce_intent_label(toks[0])
    slots = [
        it,
        toks[1] if len(toks) > 1 else _WIRE_EMPTY,
        toks[2] if len(toks) > 2 else _WIRE_EMPTY,
        toks[3] if len(toks) > 3 else _WIRE_EMPTY,
        ";".join(toks[4:]) if len(toks) > 4 else _WIRE_EMPTY,
    ]
    return slots


def _semantic_frame_from_extractor_dict(frame_dict: dict) -> "SemanticFrame":
    """Post-process LLM JSON into a structurally valid frame (single main verb, closed intent)."""
    intent_raw = _sanitize_lemma(frame_dict.get("intent", ""))
    subj = _sanitize_lemma(frame_dict.get("subject", ""))
    verb = _sanitize_lemma(frame_dict.get("verb", ""))
    obj = _sanitize_lemma(frame_dict.get("obj", ""))
    mods = frame_dict.get("modifiers", [])
    if isinstance(mods, str):
        mods = [mods] if mods.strip() else []
    mod_list = [_sanitize_lemma(str(m)) for m in mods]
    mod_list = [m for m in mod_list if m]
    seen_m: set[str] = set()
    dedup_mods: list[str] = []
    for m in mod_list:
        k = m.strip().lower()
        if k and k not in seen_m:
            seen_m.add(k)
            dedup_mods.append(m)
    mod_list = dedup_mods[:5]
    # Move imperative verbs mistaken for intent into the verb slot.
    if intent_raw.lower() in _VERB_TYPED_AS_INTENT:
        if not verb:
            verb = intent_raw.lower()
        intent_raw = "request"
    # Keep a single lemma in verb; hoist tail words to modifiers.
    v_parts = verb.split()
    if len(v_parts) > 1:
        verb = v_parts[0]
        tail = " ".join(v_parts[1:])
        if tail:
            mod_list = [tail] + mod_list
    # Light de-dup across obj / mods
    if obj and obj in mod_list:
        mod_list = [m for m in mod_list if m != obj]

    return SemanticFrame(
        intent=_coerce_intent_label(intent_raw),
        subject=subj,
        verb=verb,
        obj=obj,
        modifiers=mod_list[:5],
    )


def _strip_leading_articles(s: str) -> str:
    """``the redundant blade server`` → ``redundant blade server``。"""
    toks = (s or "").strip().lower().split()
    while toks and toks[0] in {"the", "a", "an"}:
        toks.pop(0)
    return " ".join(toks)


def _looks_like_phrasal_verb(words: list[str]) -> tuple[str, str] | None:
    """若 ``words[0]`` 是动词且 ``words[1]`` 是 particle，返回 (verb_phrase, remainder)。"""
    if len(words) < 2:
        return None
    head = words[0].lower()
    part = words[1].lower()
    if head in _COMMON_VERB_HEADS and part in _PHRASAL_VERB_PARTICLES:
        return f"{head} {part}", " ".join(words[2:])
    return None


def _scan_verb_in_text(text: str) -> str:
    """从文本中找出第一个貌似动词的 token（先短语动词，再单动词）。"""
    toks = re.findall(r"[A-Za-z]+", (text or "").lower())
    if not toks:
        return ""
    for i, t in enumerate(toks):
        if t in _COMMON_VERB_HEADS:
            if i + 1 < len(toks) and toks[i + 1] in _PHRASAL_VERB_PARTICLES:
                return f"{t} {toks[i + 1]}"
            return t
    return ""


def _strict_slot_postprocess(source: str, frame: "SemanticFrame") -> "SemanticFrame":
    """
    确定性后处理：把 0.5B 抽错的槽位拉回 i/s/v/o/m 的本意。

    覆盖典型错例：
    - ``subject`` 里塞了短语动词（"turn off the lights"），``verb`` 却放成介词 "in"。
    - ``verb`` 是冠词/介词/系动词；``modifiers`` 重复 obj。
    """
    src = (source or "").strip()
    src_low = src.lower()

    intent = (frame.intent or "info").strip().lower()
    subj = (frame.subject or "").strip()
    verb = (frame.verb or "").strip()
    obj = (frame.obj or "").strip()
    mods = list(frame.modifiers or [])

    # 1) subject 里夹带短语动词 → 重排
    subj_words = subj.split()
    if subj_words:
        pv = _looks_like_phrasal_verb(subj_words)
        if pv is not None:
            phr, remainder = pv
            new_obj = _strip_leading_articles(remainder)
            if not verb or verb.lower() in _NON_VERB_HEADS or " " not in verb:
                verb = phr
            if new_obj and (not obj or obj.lower() in _NON_VERB_HEADS):
                obj = new_obj
            subj = ""

    # 2) verb 仍是介词/冠词 → 从 subject 或源文本里找一个真动词
    if (not verb) or verb.lower() in _NON_VERB_HEADS:
        scanned = _scan_verb_in_text(subj) or _scan_verb_in_text(src)
        if scanned:
            verb = scanned

    # 3) 若 verb 仍是单字母小品词或在禁用集合 → 清空（避免误导后端）
    if verb and verb.lower() in _NON_VERB_HEADS:
        verb = ""

    # 4) 把孤立介词放进 modifiers 而不是 verb：例如 "in"
    #    若 obj 仍空但源文本含 "in <something>" 这样的状语，就放到 modifiers 里
    if obj == "" and verb:
        # 简单地从源文中找 "<verb> <obj_head>" 后面的词作为 obj
        m = re.search(rf"\b{re.escape(verb.split()[0])}\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z\-\s]{{1,40}})", src_low)
        if m:
            cand = _strip_leading_articles(m.group(1))
            cand_words = cand.split()[:3]
            obj = " ".join(cand_words)

    # 5) modifiers 不应与 obj 重复，剔除空串
    mods = [m for m in mods if m and m.strip().lower() != obj.lower()]

    # 6) intent 兜底：祈使句默认 request；中性陈述默认 info（已在 prompt 提示）
    if intent not in _KNOWN_INTENTS:
        intent = "info"

    return SemanticFrame(
        intent=intent,
        subject=subj,
        verb=verb,
        obj=obj,
        modifiers=mods[:5],
    )


@dataclass
class SemanticFrame:
    """
    Core semantic slots for one sentence.

    **Wire order (always five physical slots):**
      1) intent — speech-act only (alert/request/state/action/info)
      2) subject — optional (``*`` on wire if empty)
      3) verb — single main predicate lemma (optional)
      4) obj — nominal object / patient (optional)
      5) modifiers — adjuncts concatenated with ``;`` (optional / ``*`` if none)

    Packed as ``intent|subject|verb|obj|modifiers`` — never omits separators.
    """

    intent:    str = "info"
    subject:   str = ""
    verb:      str = ""
    obj:       str = ""
    modifiers: list = field(default_factory=list)

    def to_compact(self) -> str:
        """Five-field pipe frame; blank core slots serialize as '{WE}'."""
        it = _coerce_intent_label(self.intent)
        sub = _sanitize_lemma(self.subject)
        vb = _sanitize_lemma(self.verb)
        ob = _sanitize_lemma(self.obj)
        tail = _encode_modifier_cell(self.modifiers)
        return "|".join(
            [
                it if it else "info",
                sub if sub else _WIRE_EMPTY,
                vb if vb else _WIRE_EMPTY,
                ob if ob else _WIRE_EMPTY,
                tail,
            ]
        )

    @classmethod
    def from_compact(cls, s: str) -> "SemanticFrame":
        parts = wire_fields_loose(s)
        frame = cls()
        frame.intent = _coerce_intent_label(parts[0])
        frame.subject = _from_wire_segment(parts[1])
        frame.verb = _from_wire_segment(parts[2])
        frame.obj = _from_wire_segment(parts[3])
        cell = parts[4]
        if not cell or cell == _WIRE_EMPTY:
            frame.modifiers = []
        else:
            frame.modifiers = [m.strip() for m in cell.split(";") if m.strip() and m != _WIRE_EMPTY]
        return frame

    def compression_ratio(self, original_text: str) -> float:
        compact = self.to_compact()
        return len(compact) / len(original_text) if original_text else 1.0


# TX 编码：校验模型输出是否锚定在原文，失败则触发一次纠错重抽。
_ENCODER_STOP_TOKENS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "has", "have", "had", "not", "but", "into", "onto", "they", "them", "his",
    "her", "its", "our", "your", "their",
})

_ALERT_LEXEMES = frozenset(
    (
        "warn",
        "warning",
        "warned",
        "warns",
        "alert",
        "alerts",
        "emergency",
        "urgent",
        "danger",
        "hazard",
        "critical",
        "damage",
        "damaged",
        "catastrophe",
        "evacuate",
        "evacuation",
        "beware",
        "immediate",
        "immediately",
        "unsafe",
        "peril",
        "fatal",
        "severe",
        "outbreak",
        "contamination",
        "spill",
        "explosion",
        "fire",
        "flooding",
        "storm",
        "threat",
        "threatening",
        "mandatory",
        "compulsory",
        "prohibited",
        "banned",
        "recall",
        "advisory",
        "bulletin",
        "crises",
        "crisis",
        "imminent",
        "looming",
    )
)


def _core_slot_tokens(frame: SemanticFrame) -> list[str]:
    """subject / verb / obj 中的 ≥3 字母词片（去掉常见虚词），用于与原文重叠检测。"""
    out: list[str] = []
    for fld in (frame.subject, frame.verb, frame.obj):
        s = (fld or "").strip().lower()
        if not s or s == _WIRE_EMPTY:
            continue
        for t in re.findall(r"[a-z]{3,}", s):
            if t not in _ENCODER_STOP_TOKENS:
                out.append(t)
    return out


def _modifier_tokens(frame: SemanticFrame) -> list[str]:
    toks: list[str] = []
    for m in frame.modifiers or []:
        for t in re.findall(r"[a-z]{3,}", str(m).lower()):
            if t not in _ENCODER_STOP_TOKENS:
                toks.append(t)
    return toks


def _token_in_source(tok: str, src_low: str, src_words: set[str]) -> bool:
    """轻度词形：stored/store、switched/switch 等。"""
    if tok in src_words:
        return True
    if tok in src_low:
        return True
    if tok.endswith("ied") and len(tok) > 4:
        if (tok[:-3] + "y") in src_words:
            return True
    if tok.endswith("es") and len(tok) > 4:
        if tok[:-2] in src_words or tok[:-1] in src_words:
            return True
    if tok.endswith("ed") and len(tok) > 4:
        stem = tok[:-2]
        if stem in src_words or stem in src_low:
            return True
        if tok[:-1] in src_words:
            return True
    if tok.endswith("ing") and len(tok) > 4:
        stem = tok[:-3]
        if stem in src_words or stem + "e" in src_words:
            return True
    return False


def _encoder_output_plausible(source: str, frame: SemanticFrame) -> tuple[bool, str]:
    """返回 (是否通过, 简短原因)。失败时触发纠错重抽 prompt。"""
    src = (source or "").strip()
    if not src:
        return True, ""
    src_low = src.lower()
    src_words = set(re.findall(r"[a-z]{3,}", src_low))

    cit = (frame.intent or "").strip().lower()
    if cit == "alert":
        if not any(w in src_low for w in _ALERT_LEXEMES):
            return False, "intent_alert_without_cue"

    core = _core_slot_tokens(frame)
    if not core:
        return True, ""

    hits = sum(1 for t in core if _token_in_source(t, src_low, src_words))
    need = max(2, int(0.45 * len(core)) + (1 if len(core) >= 3 else 0))
    if hits < min(need, len(core)):
        return False, "slot_words_not_in_source"

    mod_toks = _modifier_tokens(frame)
    if mod_toks:
        mh = sum(1 for t in mod_toks if _token_in_source(t, src_low, src_words))
        if mh < max(1, int(0.35 * len(mod_toks))) and len(mod_toks) >= 2:
            return False, "modifiers_not_in_source"

    return True, ""


_REPAIR_ENCODE_PROMPT = (
    "Your PREVIOUS JSON extraction was INVALID for semantic communication.\n"
    "Reason code: {reason}\n\n"
    "SOURCE sentence (copy facts ONLY from here — no customers/warnings/tomorrow unless literally written):\n"
    "{text}\n\n"
    "Extract again. RULES:\n"
    "• Every content word in subject, verb, obj MUST appear in the SOURCE (or clear inflection: stored/store).\n"
    "• Neutral descriptions → intent is usually \"info\" or \"state\", NOT \"alert\".\n"
    "• Use \"alert\" ONLY if the source mentions warning/emergency/urgent/danger/evacuation/immediate threat.\n"
    "• Do NOT invent people (customer/person), generic warnings, or \"by tomorrow\" unless in SOURCE.\n"
    "• modifiers: only time/place/manner FROM SOURCE (e.g. on the redundant blade server).\n\n"
    "Output VALID JSON ONLY:\n"
    '{{\n  "intent": "...",\n  "subject": "...",\n  "verb": "...",\n  "obj": "...",'
    '\n  "modifiers": ["..."]\n}}\n'
)


# ══════════════════════════════════════════════
# Encoder (TX)
# ══════════════════════════════════════════════


class LLMSemanticEncoder:
    """
    LLM-backed semantic encoder driven by a constrained JSON prompt.

    Compared to hand rules:
      1) less brittle maintenance of slot lexicons
      2) better generalisation to paraphrases
      3) captures richer predicate-argument structure
      4) domain portability with prompt edits only
    """

    _EXTRACTION_PROMPT = (
        "You extract a FIXED semantic frame for noisy-channel semantic communication.\n"
        "Obey FIELD SEMANTICS EXACTLY. Output VALID JSON ONLY — no markdown, no extra text.\n\n"
        "GROUNDING (critical):\n"
        "• Copy CONTENT WORDS for subject / verb / obj ONLY from the Sentence below "
        "(same lemmas or normal inflections: stored/store, switches/switch).\n"
        "• Do NOT invent customers, warnings, generic \"damage\", or \"by tomorrow\" unless those words appear in the Sentence.\n"
        "• Neutral facts / technical descriptions → intent is usually \"info\" or \"state\", NOT \"alert\".\n"
        "• Use \"alert\" ONLY if the Sentence signals emergency / urgent danger / warning "
        "(words like emergency, urgent, warn, danger, evacuation, immediate threat, etc.).\n\n"
        "Few-shot (match pattern):\n"
        "Sentence: Lab technicians stored backup logs on the redundant blade server.\n"
        '{{"intent":"info","subject":"lab technicians","verb":"stored","obj":"backup logs",'
        '"modifiers":["on the redundant blade server"]}}\n'
        "Sentence: Coastal radar switched to low-power sweep during the calibration window.\n"
        '{{"intent":"info","subject":"coastal radar","verb":"switched","obj":"low power sweep",'
        '"modifiers":["during the calibration window"]}}\n'
        "Sentence: The patient needs immediate attention.\n"
        '{{"intent":"alert","subject":"patient","verb":"needs","obj":"immediate attention","modifiers":[]}}\n'
        "Sentence: Turn off the lights in the kitchen.\n"
        '{{"intent":"request","subject":"","verb":"turn off","obj":"lights",'
        '"modifiers":["in the kitchen"]}}\n'
        "Sentence: The meeting has been rescheduled to monday.\n"
        '{{"intent":"request","subject":"meeting","verb":"rescheduled","obj":"monday","modifiers":[]}}\n\n'
        "Fields:\n"
        "  1) intent: exactly one of [alert, request, state, action, info] — speech-act class ONLY.\n"
        "  2) subject: main WHO/WHAT NP from the Sentence; \"\" only if implicit.\n"
        "  3) verb: ONE main verb lemma from the Sentence.\n"
        "  4) obj: theme/patient of that verb from the Sentence.\n"
        "  5) modifiers: 0–5 short adjuncts copied from the Sentence (time/place/manner).\n"
        "  • Imperatives (\"turn off the lights…\"): VERB = \"turn off\" / \"switch off\"; OBJ = head noun (\"lights\"); "
        "SUBJECT \"\" if implicit; place/time ONLY in modifiers — never put \"in\" alone as VERB.\n\n"
        '• Forbidden inside strings: "|" ";" "*" (use spaces).\n\n'
        "Sentence:\n{text}\n\n"
        "JSON:\n"
        '{{\n  "intent": "...",\n  "subject": "...",\n  "verb": "...",\n  "obj": "...",'
        '\n  "modifiers": ["..."]\n}}\n'
    )

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.model_name = model_name
        self._pipe = None
        self._loaded = False
        # 文本→SemanticFrame 缓存：同句不同 SNR/信道复用 forward（do_sample=False，确定性）
        self._frame_cache: dict[str, SemanticFrame] = {}

    def _load(self):
        if self._loaded:
            return self._pipe is not None
        self._loaded = True
        try:
            import torch
            from transformers import pipeline

            if LLM_FORCE_CPU:
                print(
                    f"  [LLM-Encoder] Loading {self.model_name} (CPU, time-for-space / --llm-cpu) ..."
                )
                self._pipe = pipeline(
                    "text-generation",
                    model=self.model_name,
                    torch_dtype=torch.float32,
                    device=-1,
                    trust_remote_code=True,
                )
                print("  [LLM-Encoder] Model ready")
                return True

            use_cuda = bool(torch.cuda.is_available())
            if use_cuda:
                try:
                    print(f"  [LLM-Encoder] Loading {self.model_name} (GPU)...")
                    self._pipe = pipeline(
                        "text-generation",
                        model=self.model_name,
                        torch_dtype=torch.float16,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                    print("  [LLM-Encoder] Model ready")
                    return True
                except Exception as gpu_error:
                    print(f"  [LLM-Encoder] GPU load failed: {gpu_error}")
                    print("  [LLM-Encoder] Falling back to CPU...")

            print(f"  [LLM-Encoder] Loading {self.model_name} (CPU)...")
            self._pipe = pipeline(
                "text-generation",
                model=self.model_name,
                torch_dtype=torch.float32,
                device=-1,
                trust_remote_code=True,
            )
            print("  [LLM-Encoder] Model ready")
            return True
        except Exception as e:
            print(f"  [LLM-Encoder] Model load failed: {e}")
            print("  [LLM-Encoder] Rule encoder unavailable in this build")
            return False

    def encode(self, text: str) -> SemanticFrame:
        if not self._load():
            raise RuntimeError(
                "LLM encoder unavailable. Install transformers and torch, "
                "and ensure the checkpoint is reachable locally or via HuggingFace Hub."
            )

        cache_key = text or ""
        cached = self._frame_cache.get(cache_key)
        if cached is not None:
            return cached

        pad_id = None
        if hasattr(self._pipe.tokenizer, "pad_token_id") and self._pipe.tokenizer.pad_token_id is not None:
            pad_id = self._pipe.tokenizer.pad_token_id
        elif hasattr(self._pipe.tokenizer, "eos_token_id") and self._pipe.tokenizer.eos_token_id is not None:
            pad_id = self._pipe.tokenizer.eos_token_id

        gen_kwargs = {
            "max_new_tokens": 160,
            "do_sample": False,
            "top_k": None,
            "top_p": None,
            "temperature": None,
            "return_full_text": False,
        }
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id

        def generate_frame(prompt: str) -> SemanticFrame:
            out = self._pipe(prompt, **gen_kwargs)
            generated = out[0]["generated_text"].strip()
            json_str = self._extract_json(generated)
            if not json_str:
                raise RuntimeError("No JSON object found in LLM output")
            frame_dict = json.loads(json_str)
            return _semantic_frame_from_extractor_dict(frame_dict)

        # 源端笔误规范化：把 OCR/ASR 笔误（wariehouse/beforxe）拉回 canonical 词
        # 这是 LLM 语义通信对源端噪声的关键优势点；后续 grounding 检查也用规范化后的文本
        text_canon = _canonicalize_source_typos(text)
        if text_canon != text:
            text = text_canon

        prompt_a = self._EXTRACTION_PROMPT.format(text=text)
        try:
            frame = generate_frame(prompt_a)
            frame = _strict_slot_postprocess(text, frame)
            ok, reason = _encoder_output_plausible(text, frame)
            if not ok:
                print(f"  [LLM-Encoder] grounding check failed ({reason}), one retry...")
                prompt_b = _REPAIR_ENCODE_PROMPT.format(reason=reason, text=text)
                frame = generate_frame(prompt_b)
                frame = _strict_slot_postprocess(text, frame)
                ok2, r2 = _encoder_output_plausible(text, frame)
                if not ok2:
                    print(f"  [LLM-Encoder] retry still failed grounding ({r2}); continuing with best-effort frame.")
            # 结构化截断：清掉 canonicalization 仍未拉回词表的 OOV 残留（如 ``wariehkje``、``afp``）
            # 宁可整槽变 ``*`` 也不让错字穿到下游——这是 LLM 语义系统对重源端噪声的关键容错动作
            frame = _drop_oov_slot_tokens(frame)
            self._frame_cache[cache_key] = frame
            return frame
        except Exception as e:
            raise RuntimeError(f"Semantic frame extraction failed: {e}") from e

    def _extract_json(self, text: str) -> str | None:
        """Parse the first JSON object in ``text`` (ignore trailing model chatter / second JSON)."""
        decoder = json.JSONDecoder()
        search_from = 0
        text = text.strip()
        while search_from <= len(text):
            i = text.find("{", search_from)
            if i < 0:
                return None
            try:
                _obj, end = decoder.raw_decode(text, i)
                return text[i:end]
            except json.JSONDecodeError:
                search_from = i + 1
        return None


# ══════════════════════════════════════════════
# RX front-end: length-bucketed Levenshtein funnel → Top-k → SBERT rerank
# ══════════════════════════════════════════════

# Frequent English lemmas (wordfreq) merged with curated domain lemmas.
RECEIVER_WORDFREQ_TOP_N = 50_000

# 整帧载荷尾部 CRC32（big-endian）；校验通过则跳过拼写漏斗，仅做 ``SemanticFrame`` 规范化。
_FRAME_CRC_SIZE = 4
# 二进制五槽载荷 magic：比特域不出现 ASCII '|'(0x7c)，减轻无编码 BPSK 下与 'l'(0x6c) 单比特混淆。
_WHOLE_FRAME_MAGIC_V2 = b"SCv2"
# v3 加入：容忍式 magic 检测 + 每槽 16-bit CRC + 1 字节长度冗余（u8 len, u8 ~len）
_WHOLE_FRAME_MAGIC_V3 = b"SCv3"
# magic 容忍：32 bit 中允许 ≤ 4 bit 翻转视为「相同」
_MAGIC_BIT_TOLERANCE_V3 = 4
# 槽内 CRC16 多项式：CCITT-FALSE
_CRC16_POLY = 0x1021
_CRC16_INIT = 0xFFFF
# 由接收串抽出的词数过少则闭集不可靠，回退全词表。
_CLOSED_LEXICON_MIN_TOKENS = 6


def _crc16_ccitt(data: bytes) -> int:
    crc = _CRC16_INIT
    for b in data:
        crc ^= (b & 0xFF) << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ _CRC16_POLY) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc & 0xFFFF


def _hamming_bytes(a: bytes, b: bytes) -> int:
    n = min(len(a), len(b))
    d = 0
    for i in range(n):
        x = (a[i] ^ b[i]) & 0xFF
        while x:
            d += x & 1
            x >>= 1
    return d


def _bytes_to_bits(data: bytes) -> np.ndarray:
    bits: list[int] = []
    for byte in data:
        for k in range(8):
            bits.append((byte >> (7 - k)) & 1)
    return np.asarray(bits, dtype=int)


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    bits = np.asarray(bits, dtype=int).ravel()
    n = (len(bits) // 8) * 8
    out = bytearray()
    for i in range(0, n, 8):
        v = 0
        for k in range(8):
            v = (v << 1) | int(bits[i + k])
        out.append(v & 0xFF)
    return bytes(out)


def _pack_binary_five_slots_v3(fields: list[str], *, repetition: int = 1) -> bytes:
    """
    SCv3 帧格式（鲁棒）：

      magic(4) + 5 × [u8 len, u8 ~len, u16_be CRC16, bytes(len)]
      其中每个槽位字节段如 ``repetition`` >1，则 ``bytes`` 替换为
      ``slot_body × repetition`` 三连发，接收端字节级多数表决。

    设计意图：
    - 容忍式 magic（不要求精确比对）→ ``_decode_whole_frame_body``
    - 每槽独立 CRC16 → 部分槽损坏不污染其它槽
    - 长度字段 ``u8 len`` 与 ``u8 ~len`` 互补 → 长度域单比特错可恢复
    - 槽体复制 + 多数表决 → 在低 SNR 下实质提升恢复率（O(p²) vs O(p)）
    """
    seq = list(fields[:5])
    while len(seq) < 5:
        seq.append("")
    rep = max(1, int(repetition))
    buf = bytearray(_WHOLE_FRAME_MAGIC_V3)
    buf.append(rep & 0xFF)  # 1 byte: 复制因子，便于接收端解析
    for f in seq:
        raw = (f or "").encode("utf-8")
        if len(raw) > 255:
            raw = raw[:255]
        ln = len(raw) & 0xFF
        buf.append(ln)
        buf.append((~ln) & 0xFF)
        crc = _crc16_ccitt(raw)
        buf.extend(crc.to_bytes(2, "big"))
        for _ in range(rep):
            buf.extend(raw)
    return bytes(buf)


def _bytewise_majority(parts: list[bytes]) -> bytes:
    """同长度多份字节序列 → 逐字节按位多数表决。``len(parts) >= 1``。"""
    if not parts:
        return b""
    if len(parts) == 1:
        return parts[0]
    n = min(len(p) for p in parts)
    out = bytearray(n)
    half = len(parts) / 2
    for i in range(n):
        bits_count = [0] * 8
        for p in parts:
            byte = p[i]
            for k in range(8):
                bits_count[k] += (byte >> (7 - k)) & 1
        v = 0
        for k in range(8):
            v = (v << 1) | (1 if bits_count[k] > half else 0)
        out[i] = v
    return bytes(out)


def _unpack_binary_five_slots_v3(
    blob: bytes,
    *,
    magic_offset: int,
) -> tuple[list[str], list[bool]] | None:
    """
    解 SCv3。返回 (五段字符串, 槽 OK 掩码)；解析完全失败返回 None。

    每个槽独立失败：单槽的长度/CRC 损坏不会阻断后续槽位，剩余空间不足时填 ``*``/False。
    ``magic_offset`` 为容忍式 magic 检测得到的起始位置（≠0 时即按位移解析）。
    """
    base_min = magic_offset + 5
    if len(blob) < base_min:
        return None
    off = magic_offset + 4
    rep = max(1, blob[off] & 0xFF)
    if rep > 8:  # 异常复制因子保险
        rep = 1
    off += 1
    fields: list[str] = []
    oks: list[bool] = []

    for _ in range(5):
        if off + 4 > len(blob):
            fields.append(_WIRE_EMPTY)
            oks.append(False)
            continue
        ln_a = blob[off] & 0xFF
        ln_b_inv = blob[off + 1] & 0xFF
        ln_b = (~ln_b_inv) & 0xFF
        crc_expected = int.from_bytes(blob[off + 2 : off + 4], "big")
        off += 4

        # 长度冗余：先用 a 与 b 一致或较小（不会越界）的候选；二者不等时同时尝试
        if ln_a == ln_b:
            cand_lens = [ln_a]
        else:
            cand_lens = sorted({ln_a, ln_b}, key=lambda v: (v != ln_a, v))

        chosen_field = ""
        chosen_ok = False
        used_ln = cand_lens[0]
        for ln in cand_lens:
            need = ln * rep
            if off + need > len(blob):
                continue
            copies = [blob[off + i * ln : off + (i + 1) * ln] for i in range(rep)]
            voted = _bytewise_majority(copies) if rep > 1 else copies[0]
            try:
                txt = voted.decode("utf-8")
            except UnicodeDecodeError:
                txt = voted.decode("utf-8", errors="replace")
            if _crc16_ccitt(voted) == crc_expected:
                chosen_field, chosen_ok = txt, True
                used_ln = ln
                break
            if not chosen_field:
                chosen_field = txt
                used_ln = ln

        # 推进偏移：若候选长度均无可用空间，按 0 推进，让后续槽位仍有机会被解析
        need_chosen = used_ln * rep
        if off + need_chosen <= len(blob):
            off += need_chosen
        # else: keep off; remaining slots will see "out of buffer" and be marked empty

        fields.append(chosen_field if chosen_field else _WIRE_EMPTY)
        oks.append(chosen_ok)

    return fields, oks


def _find_magic_v3(blob: bytes) -> int:
    """按容忍 Hamming 距离扫描 SCv3 magic 起始；找不到返回 -1。优先精确匹配。"""
    needle = _WHOLE_FRAME_MAGIC_V3
    n = len(needle)
    if len(blob) < n:
        return -1
    if blob[:n] == needle:
        return 0
    best_idx = -1
    best_d = 33
    for i in range(min(8, len(blob) - n + 1)):
        d = _hamming_bytes(blob[i : i + n], needle)
        if d < best_d:
            best_d = d
            best_idx = i
    if best_idx >= 0 and best_d <= _MAGIC_BIT_TOLERANCE_V3:
        return best_idx
    return -1


def _pack_binary_five_slots(fields: list[str]) -> bytes:
    """旧 SCv2：magic + 5×(u16_be 长度 + UTF‑8 段)。仅向后兼容、不再作为默认。"""
    seq = list(fields[:5])
    while len(seq) < 5:
        seq.append("")
    buf = bytearray(_WHOLE_FRAME_MAGIC_V2)
    for f in seq:
        raw = (f or "").encode("utf-8")
        if len(raw) > 65535:
            raw = raw[:65535]
        buf.extend(len(raw).to_bytes(2, "big"))
        buf.extend(raw)
    return bytes(buf)


def _unpack_binary_five_slots(blob: bytes) -> list[str] | None:
    if len(blob) < 4 + 10 or blob[:4] != _WHOLE_FRAME_MAGIC_V2:
        return None
    off = 4
    fields: list[str] = []
    for _ in range(5):
        if off + 2 > len(blob):
            return None
        ln = int.from_bytes(blob[off : off + 2], "big")
        off += 2
        if ln > 65535 or off + ln > len(blob):
            return None
        chunk = blob[off : off + ln]
        off += ln
        try:
            fields.append(chunk.decode("utf-8"))
        except UnicodeDecodeError:
            fields.append(chunk.decode("utf-8", errors="replace"))
    return fields


def _decode_whole_frame_body(body_rx: bytes) -> tuple[list[str], list[bool], str]:
    """
    CRC32 剥离后的字节 → (五槽, 槽级 OK 掩码, wire_kind)。

    - 优先 SCv3（容忍 magic + 槽 CRC16 + 长度冗余 + 复制表决）
    - 其次旧版 SCv2 严格匹配
    - 最后 UTF‑8 ``pipe`` 旧格式（兼容路径）
    """
    if len(body_rx) >= 5:
        idx = _find_magic_v3(body_rx)
        if idx >= 0:
            parsed = _unpack_binary_five_slots_v3(body_rx, magic_offset=idx)
            if parsed is not None:
                fields, oks = parsed
                # 至少有一个槽 CRC16 通过 → 仍按 v3 处理（可保留好槽）
                # 全失败但已得到「尽力而为」的字符串 → 仍标记 v3，便于 RX 闭集 Levenshtein 修复
                kind = "binary_v3" if any(oks) else "binary_v3_partial"
                # 若全部为 _WIRE_EMPTY 则报告 truncated（让 RX 闭集兜底拼）
                if all(f in {_WIRE_EMPTY, ""} for f in fields):
                    kind = "binary_v3_truncated"
                return fields, oks, kind
            return (
                ["info", _WIRE_EMPTY, _WIRE_EMPTY, _WIRE_EMPTY, _WIRE_EMPTY],
                [False] * 5,
                "binary_v3_truncated",
            )

    if len(body_rx) >= 4 and body_rx[:4] == _WHOLE_FRAME_MAGIC_V2:
        parsed_v2 = _unpack_binary_five_slots(body_rx)
        if parsed_v2 is not None:
            return parsed_v2, [False] * 5, "binary_v2"
        return (
            ["info", _WIRE_EMPTY, _WIRE_EMPTY, _WIRE_EMPTY, _WIRE_EMPTY],
            [False] * 5,
            "binary_v2_truncated",
        )

    try:
        s = body_rx.decode("utf-8")
    except UnicodeDecodeError:
        s = body_rx.decode("utf-8", errors="replace")
    fields = wire_fields_loose(s)
    return fields, [False] * 5, "pipe_utf8_legacy"


def _derive_closed_lexicon_from_segments(segments: list[str]) -> frozenset:
    """
    从接收到的五段 pipe 串中提取英文词根（≥2 字母），并与意图闭集、域词合并；
    用于 CRC 失败时的槽位纠错，避免在全 wordfreq 上乱跑。
    """
    bag: set[str] = set(_KNOWN_INTENTS)
    bag.update(_DOMAIN_VOCAB)
    for seg in segments:
        for tok in re.findall(r"[a-z]{2,}", (seg or "").lower()):
            bag.add(tok)
    return frozenset(w for w in bag if str(w).isalpha())


SPELL_TOP_K_ROBUST = 15
SPELL_TOP_K_TIGHT = 12
# 闭集 + SBERT 重排容易把乱码「硬拽」成高频无关词；低置信或与观测差距不足时保留观测串。
_RERANK_MIN_CONFIDENCE = 0.14
_RERANK_MARGIN_OVER_OBS = 0.035
SBERT_RECEIVER_MODEL = _semantic_cfg.SBERT_REPO_ID  # 与 evaluator 同一 MiniLM（本地路径解析见 config）

_DOMAIN_VOCAB = frozenset((
    "alert request state action info emergency patient meeting train flight power bridge "
    "water fire rescue communication server weather temperature system systems sector "
    "needs send turn confirm report schedule reschedule arrives deploy restore contain "
    "delay close expect operate establish require drop "
    "immediate urgent emergency now today tomorrow monday tuesday wednesday thursday "
    "friday saturday sunday morning afternoon evening sector district eastern western "
    "northern southern site zero five nine attention report link supply outage "
    "repairs maintenance evacuation deployment traffic normal normally successfully "
    "safely completely rescheduled delayed closed restored established operating "
    "contained expected required deployed "
    "help traffic available complete full high low critical required confirm "
    "attendance email maintenance rainfall heavy below above behind ahead"
).split())

_RECEIVER_VOCAB: frozenset | None = None
_VOCAB_LENGTH_INDEX: dict[int, tuple[str, ...]] | None = None
_WORDFREQ_NOTICE_PRINTED = False

# Frozen SBERT rows for vocab words — used when sibling context is empty (fast cosine).
_RECV_EMB_MATRIX: np.ndarray | None = None  # shape ( |V|, d ), row-wise L2-normalized
_RECV_EMB_ROW: dict[str, int] | None = None
_SBERT_RX_MODEL = None  # lazily SentenceTransformer
_SBERT_RX_FAILED = False


def _build_receiver_vocabulary() -> tuple[frozenset, dict[int, tuple[str, ...]]]:
    """Domain lemmas united with ``wordfreq`` English head ranks."""
    global _WORDFREQ_NOTICE_PRINTED
    words: set[str] = set(_DOMAIN_VOCAB)

    try:
        from wordfreq import top_n_list

        for w in top_n_list("en", RECEIVER_WORDFREQ_TOP_N):
            if w.isalpha():
                words.add(w.lower())
    except ImportError:
        if not _WORDFREQ_NOTICE_PRINTED:
            print(
                "  [Receiver] `wordfreq` not installed — domain fallback only.\n"
                "             pip install wordfreq  (English closed-set repair)"
            )
            _WORDFREQ_NOTICE_PRINTED = True

    vocab = frozenset(w for w in words if w.isalpha() and len(w) > 0)
    buckets: dict[int, list[str]] = {}
    for w in sorted(vocab):
        buckets.setdefault(len(w), []).append(w)
    length_index = {ln: tuple(lst) for ln, lst in buckets.items()}
    return vocab, length_index


def _ensure_receiver_vocabulary() -> None:
    global _RECEIVER_VOCAB, _VOCAB_LENGTH_INDEX
    if _RECEIVER_VOCAB is None:
        _RECEIVER_VOCAB, _VOCAB_LENGTH_INDEX = _build_receiver_vocabulary()


def get_receiver_vocabulary() -> frozenset:
    """Frozen English lexicon (plus domain lemmas) for non-intent repair."""
    _ensure_receiver_vocabulary()
    return _RECEIVER_VOCAB


def _has_degenerate_repetition(text: str, *, max_run: int = 3) -> bool:
    """
    检测 LLM 退化重复生成：连续 ≥ ``max_run`` 次出现同一 token，或同一 bigram 出现 ≥ ``max_run`` 次。

    Qwen 0.5B 在 OOV 槽词（``mmlockd``）上常出现 ``X, X, X, X, ...`` 退化输出，
    这里捕获后让 ``TransformersReconstructor`` 降级到规则模板。
    """
    if not text:
        return False
    toks = re.findall(r"[A-Za-z]+", text.lower())
    if len(toks) < max_run:
        return False
    run = 1
    for i in range(1, len(toks)):
        if toks[i] == toks[i - 1]:
            run += 1
            if run >= max_run:
                return True
        else:
            run = 1
    if len(toks) >= 2 * max_run:
        from collections import Counter
        bigrams = list(zip(toks, toks[1:]))
        if bigrams and Counter(bigrams).most_common(1)[0][1] >= max_run:
            return True
    return False


def _filter_slot_to_known_tokens(slot_text: str) -> str:
    """
    Slot 词表过滤：保留属于词表的 token，丢弃仍是 OOV 的残留。

    ``_canonicalize_source_typos`` 只能修编辑距离 ≤ 2 的笔误；rate ≥ 0.30 时
    源端被破坏到 ``wariehkje afp`` 这种距 ``warehouse gate`` ≥ 4 的程度，
    canonicalization 修不动。这里在编码后再把 OOV 残留剔除，宁可丢失细节
    也不让错字进到 frame，下游的规则模板会基于剩余干净 token 拼出语义短句。
    """
    if not slot_text:
        return slot_text
    if slot_text == _WIRE_EMPTY:
        return slot_text
    _ensure_receiver_vocabulary()
    if _RECEIVER_VOCAB is None:
        return slot_text
    tokens = re.findall(r"[A-Za-z]+", slot_text)
    if not tokens:
        return slot_text
    keep = [t for t in tokens if t.lower() in _RECEIVER_VOCAB or len(t) <= 1]
    if not keep:
        return ""
    if len(keep) == len(tokens):
        return slot_text
    return " ".join(keep)


def _drop_oov_slot_tokens(frame: SemanticFrame) -> SemanticFrame:
    """对五槽分别做 ``_filter_slot_to_known_tokens``。空槽统一回写 ``*``。"""
    def _norm(s: str) -> str:
        s2 = _filter_slot_to_known_tokens(s)
        return s2 if s2 else _WIRE_EMPTY

    return SemanticFrame(
        intent=frame.intent or "info",
        subject=_norm(frame.subject),
        verb=_norm(frame.verb),
        obj=_norm(frame.obj),
        modifiers=[_norm(m) for m in (frame.modifiers or [])],
    )


def _canonicalize_source_typos(text: str, *, max_edit: int = 2) -> str:
    """
    源端笔误规范化：把不在英文词表里的 token 用编辑距离 ≤ ``max_edit`` 的最近词替换。

    这是「语义通信」相对传统数字的核心优势之一——传输**前**就把 OCR / ASR / 键盘笔误
    canonical 化，避免错字进入语义槽位拖累后端重建（``wariehouse`` → ``warehouse``，
    ``beforxe`` → ``before``）。

    实现：滑窗扫描 ``_VOCAB_LENGTH_INDEX[len ± 2]``，``_edit_distance`` 取最小且 ≤ ``max_edit``
    的唯一候选；如最小候选并列多个，保守不替换以避免误改。
    """
    if not text:
        return text
    _ensure_receiver_vocabulary()
    if _RECEIVER_VOCAB is None or _VOCAB_LENGTH_INDEX is None:
        return text
    parts = re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
    out: list[str] = []
    for tok in parts:
        if not tok or not tok[0].isalpha() or len(tok) <= 2:
            out.append(tok)
            continue
        low = tok.lower()
        if low in _RECEIVER_VOCAB:
            out.append(tok)
            continue
        best: str | None = None
        best_d = max_edit + 1
        ties = 0
        for delta in range(-max_edit, max_edit + 1):
            cand_pool = _VOCAB_LENGTH_INDEX.get(len(low) + delta, ()) or ()
            for cand in cand_pool:
                d = _edit_distance(low, cand)
                if d < best_d:
                    best, best_d, ties = cand, d, 1
                elif d == best_d:
                    ties += 1
        if best is not None and best_d <= max_edit and ties == 1:
            if tok[0].isupper():
                best = best[:1].upper() + best[1:]
            out.append(best)
        else:
            out.append(tok)
    return "".join(out)


def _edit_distance(a: str, b: str) -> int:
    if len(a) > len(b):
        a, b = b, a
    row = list(range(len(a) + 1))
    for cb in b:
        new_row = [row[0] + 1]
        for i, ca in enumerate(a):
            new_row.append(min(row[i] + (ca != cb), row[i+1] + 1, new_row[-1] + 1))
        row = new_row
    return row[-1]



def _sibling_context_tokens(slots: list[str], exclude_i: int) -> list[str]:
    """Neighbor slots as alpha literals (preserve pipe order); SBERT context prefix."""
    ctx: list[str] = []
    for j, raw in enumerate(slots):
        if j == exclude_i:
            continue
        rl = raw.strip().lower()
        if not rl or rl == _WIRE_EMPTY:
            continue
        a = "".join(c for c in rl if c.isalpha()).strip()
        if not a:
            continue
        ctx.append(a)
    return ctx


def _get_receiver_sbert():
    """SentenceTransformer for lexical reranking (lazy, shared with evaluator class of model)."""
    global _SBERT_RX_MODEL, _SBERT_RX_FAILED
    if _SBERT_RX_FAILED:
        return None
    if _SBERT_RX_MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            resolved = _semantic_cfg.resolve_sbert_path_for_sentence_transformers()
            _SBERT_RX_MODEL = SentenceTransformer(resolved, device=device)
        except Exception as e:
            _SBERT_RX_FAILED = True
            print(f"  [Receiver] semantic rerank disabled (SBERT unavailable): {e}")
            return None
    return _SBERT_RX_MODEL


def _warm_receiver_lexical_embeddings():
    """Pre-encode vocabulary rows once for cosine rerank without slot context."""
    global _RECV_EMB_MATRIX, _RECV_EMB_ROW
    _ensure_receiver_vocabulary()
    if _RECV_EMB_MATRIX is not None:
        return
    model = _get_receiver_sbert()
    if model is None:
        return
    words = tuple(sorted(_RECEIVER_VOCAB))
    mats = []
    batch = 384
    for i in range(0, len(words), batch):
        chunk = words[i : i + batch]
        mats.append(
            model.encode(
                list(chunk),
                batch_size=min(batch, len(chunk)),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )
    _RECV_EMB_MATRIX = np.vstack(mats).astype(np.float32, copy=False)
    _RECV_EMB_ROW = {w: j for j, w in enumerate(words)}


def _gather_spell_candidates(
    clean: str,
    *,
    vocab_closed: frozenset | set,
    length_index: dict[int, tuple[str, ...]] | None,
    full_lexicon: bool,
    threshold: int,
    length_slack: int,
    top_k: int,
) -> list[tuple[int, int, str]]:
    triples: list[tuple[int, int, str]] = []
    if full_lexicon and length_index is not None:
        lo = max(1, len(clean) - threshold - length_slack)
        hi = len(clean) + threshold + length_slack
        for ln in range(lo, hi + 1):
            for cand in length_index.get(ln, ()):
                ld = abs(len(cand) - len(clean))
                if ld > threshold + length_slack:
                    continue
                d = _edit_distance(clean, cand)
                if d <= threshold:
                    triples.append((d, ld, cand))
    else:
        for cand in sorted(vocab_closed):
            ld = abs(len(cand) - len(clean))
            if ld > threshold + length_slack:
                continue
            d = _edit_distance(clean, cand)
            if d <= threshold:
                triples.append((d, ld, cand))

    triples.sort(key=lambda t: (t[0], t[1]))
    out: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for d, ld, cand in triples:
        if cand not in seen:
            seen.add(cand)
            out.append((d, ld, cand))
        if len(out) >= top_k:
            break
    return out


def _rerank_by_semantic_cosine(
    clean: str,
    candidates: list[tuple[int, int, str]],
    context_words: list[str],
) -> str:
    """Pick among spell Top-k using SBERT cosine; 低置信时保留观测 ``clean``，避免乱替换。"""
    if not candidates:
        return clean
    if len(candidates) == 1:
        return candidates[0][2]

    model = _get_receiver_sbert()
    if model is None:
        return candidates[0][2]

    cands = [t[2] for t in candidates]
    ctx = " ".join(w for w in context_words if w).strip()

    try:
        if ctx:
            obs = f"{ctx} {clean}"
            phrases = [f"{ctx} {c}" for c in cands]
            stack = model.encode(
                [obs] + phrases,
                batch_size=len(phrases) + 1,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vo = stack[0]
            scores = (stack[1:] @ vo).astype(np.float64)
        else:
            _warm_receiver_lexical_embeddings()
            if _RECV_EMB_MATRIX is None or _RECV_EMB_ROW is None:
                return candidates[0][2]
            vo = model.encode(
                [clean],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
            rows = [_RECV_EMB_ROW[c] for c in cands]
            mat = _RECV_EMB_MATRIX[rows]
            scores = (mat @ vo).astype(np.float64)

        best_i = int(np.argmax(scores))
        best_sc = float(scores[best_i])
        if clean in cands:
            obs_sc = float(scores[cands.index(clean)])
            if best_sc < _RERANK_MIN_CONFIDENCE:
                return clean
            if best_sc - obs_sc < _RERANK_MARGIN_OVER_OBS:
                return clean
        return cands[best_i]
    except Exception as e:
        print(f"  [Receiver] semantic rerank failed, using spell argmin: {e}")
        return candidates[0][2]


def _scan_all_clean_tokens(
    noisy: str,
    vocab: frozenset,
    *,
    min_word_len: int = 4,
    max_window: int = 14,
    max_results: int = 8,
) -> list[str]:
    """长破碎串中，多次子串扫描已知词；按命中位置返回（不重叠、长词优先）。"""
    if not noisy:
        return []
    s = noisy.lower()
    if len(s) < min_word_len:
        return []
    cand_words = [
        w for w in vocab if isinstance(w, str) and min_word_len <= len(w) <= max_window
    ]
    cand_words.sort(key=len, reverse=True)
    intervals: list[tuple[int, int, str]] = []
    for w in cand_words:
        L = len(w)
        start = 0
        while start + L <= len(s):
            idx = s.find(w, start)
            if idx < 0:
                break
            # 与既有区间不重叠
            overlap = any(not (b <= idx or a >= idx + L) for a, b, _ in intervals)
            if not overlap:
                intervals.append((idx, idx + L, w))
            start = idx + 1
            if len(intervals) >= max_results:
                break
        if len(intervals) >= max_results:
            break
    intervals.sort(key=lambda x: x[0])
    return [w for _, _, w in intervals]


def _scan_substring_clean_token(
    noisy: str,
    vocab: frozenset,
    *,
    min_word_len: int = 4,
    max_window: int = 14,
) -> str | None:
    """
    长破碎串中按子串扫描词表，挑出最长且最干净的命中词。

    场景：低 SNR 下，槽体复制 K 份字节多数表决后仍可能残留 ``meetingmeetang`` 这种
    「真词 + 噪声拼接」长串。整体 Levenshtein 失效，但子串包含整段真词 ``meeting``。
    本函数先用纯子串命中（编辑距离=0）找最长命中；若空则在长度窗内做容错命中
    （Levenshtein ≤ 1）。命中即返回该真词，让闭集修复直接锁定，避免后端 LLM 接到
    长破碎串而幻觉。
    """
    if not noisy:
        return None
    s = noisy.lower()
    if len(s) < min_word_len:
        return None
    cand_words = [w for w in vocab if isinstance(w, str) and len(w) >= min_word_len]
    if not cand_words:
        return None
    cand_words.sort(key=len, reverse=True)
    for w in cand_words:
        if len(w) > max_window:
            continue
        if w in s:
            return w
    # 容错（编辑距离 ≤ 1）滑窗扫描，仅当词长 ≥ 5 时开启以避免误命中
    for w in cand_words:
        L = len(w)
        if L < 5 or L > max_window:
            continue
        for j in range(0, len(s) - L + 1):
            window = s[j : j + L]
            if _edit_distance(window, w) <= 1:
                return w
    return None


def _repair_slot_token(
    token: str,
    vocab: set | frozenset | None = None,
    context_words: list | None = None,
    *,
    tight: bool = False,
) -> str:
    """
    Slot-level RX: Levenshtein candidates within buckets → Top-k → SBERT cosine rerank.

    ``vocab is None``: ``get_receiver_vocabulary()`` across length buckets.
    ``vocab=_KNOWN_INTENTS``: intent label set only.

    ``tight``: if True, use a smaller edit ball and SPELL_TOP_K_TIGHT (matches former ``repair_compact(..., use_robust=False)``).
    """
    if context_words is None:
        context_words = []

    token = token.lower().strip()
    clean = "".join(c for c in token if c.isalpha())
    if not clean:
        return _WIRE_EMPTY

    full_lexicon = vocab is None
    if full_lexicon:
        _ensure_receiver_vocabulary()
        vocab_closed = _RECEIVER_VOCAB
        length_index = _VOCAB_LENGTH_INDEX
    else:
        vocab_closed = vocab
        length_index = None

    if clean in vocab_closed:
        return clean

    # 长破碎串（≥ 12 字符）→ 闭集子串扫描：捞出隐藏的真词，比整串 Levenshtein 鲁棒得多
    if len(clean) >= 12:
        scanned = _scan_substring_clean_token(clean, frozenset(vocab_closed))
        if scanned:
            return scanned

    if tight:
        threshold = max(1, min(3, len(clean) // 4 + 1))
        length_slack = 1
        top_k = SPELL_TOP_K_TIGHT
    else:
        threshold = max(1, min(4, len(clean) // 4 + 1))
        length_slack = 2
        top_k = SPELL_TOP_K_ROBUST

    candidates = _gather_spell_candidates(
        clean,
        vocab_closed=vocab_closed,
        length_index=length_index,
        full_lexicon=full_lexicon,
        threshold=threshold,
        length_slack=length_slack,
        top_k=top_k,
    )
    if full_lexicon:
        cw = [t[2] for t in candidates]
        if clean not in cw:
            candidates = [(0, 0, clean)] + list(candidates)
    if not candidates:
        return clean
    return _rerank_by_semantic_cosine(clean, candidates, context_words)


def _repair_modifiers_wire_cell(
    blob: str,
    ctx: list[str],
    *,
    tight: bool,
    vocab_closed: frozenset | None = None,
) -> str:
    """Field 5: semicolon- or whitespace-separated adjuncts, each through the lexical RX."""
    blob_l = (blob or "").strip().lower()
    if not blob_l or blob_l == _WIRE_EMPTY:
        return _WIRE_EMPTY
    if ";" in blob_l:
        chunks = [c.strip() for c in blob_l.split(";") if c.strip()]
    else:
        chunks = [w.strip() for w in blob_l.replace(",", " ").split() if w.strip()]
    out: list[str] = []
    for c in chunks:
        fx = _repair_slot_token(c, vocab_closed, ctx, tight=tight)
        if fx and fx != _WIRE_EMPTY:
            out.append(fx)
    return ";".join(out) if out else _WIRE_EMPTY


def _repair_frame_slots(
    segments: list[str],
    *,
    closed_lexicon: frozenset | None,
    use_robust: bool = True,
) -> list[str]:
    """五段槽位列表 → 修复后的五段（intent 始终意图闭集；其余段可选用闭集词表）。"""
    segs = list(segments[:5])
    while len(segs) < 5:
        segs.append(_WIRE_EMPTY)
    segs = segs[:5]

    tight = not use_robust
    repaired: list[str] = []
    for i in range(5):
        ctx = _sibling_context_tokens(segs, i)
        raw_i = segs[i]
        if i == 0:
            repaired.append(_repair_slot_token(raw_i, _KNOWN_INTENTS, ctx, tight=tight))
        elif i == 4:
            vocab_c = closed_lexicon if closed_lexicon is not None else None
            repaired.append(
                _repair_modifiers_wire_cell(raw_i, ctx, tight=tight, vocab_closed=vocab_c)
            )
        elif raw_i.strip() == _WIRE_EMPTY:
            repaired.append(_WIRE_EMPTY)
        else:
            if closed_lexicon is not None:
                repaired.append(_repair_slot_token(raw_i, closed_lexicon, ctx, tight=tight))
            else:
                repaired.append(_repair_slot_token(raw_i, None, ctx, tight=tight))
    return repaired


def repair_compact(noisy: str, use_robust: bool = True) -> str:
    """
    RX front-end utility aligned with ``SemanticFrame``: **always five segments**

    Slot 0 → closed intent; fields 1–3 → core lemmas; field 5 → ``;``-joined adjuncts.

    Older variable-length payloads are normalised via ``wire_fields_loose``.
    """
    n0 = (noisy or "").strip().lower()
    if not n0:
        return "|".join(wire_fields_loose(""))

    tight = not use_robust
    if "|" not in n0:
        for sep in ("!", "¦", "∣"):
            if sep in n0:
                n0 = n0.replace(sep, "|")
                break
    segments = wire_fields_loose(n0)

    repaired: list[str] = []
    for i in range(5):
        ctx = _sibling_context_tokens(segments, i)
        raw_i = segments[i]
        if i == 0:
            repaired.append(_repair_slot_token(raw_i, _KNOWN_INTENTS, ctx, tight=tight))
        elif i == 4:
            repaired.append(_repair_modifiers_wire_cell(raw_i, ctx, tight=tight, vocab_closed=None))
        elif raw_i.strip() == _WIRE_EMPTY:
            repaired.append(_WIRE_EMPTY)
        else:
            repaired.append(_repair_slot_token(raw_i, None, ctx, tight=tight))

    return "|".join(repaired)


# ══════════════════════════════════════════════
# Reconstructors (RX back-end)
# ══════════════════════════════════════════════

# Rule-backed templates keyed by coarse intent labels
_TEMPLATES = {
    "alert": [
        "{mod} {subj} {verb} {obj}",
        "{subj} {verb} {obj} {mod}",
        "{mod}: {subj} requires {obj}",
    ],
    "request": [
        "please {verb} {obj} {mod}",
        "{verb} the {obj} {mod}",
        "request: {verb} {obj}",
    ],
    "state": [
        "the {subj} {verb} {obj} {mod}",
        "{subj} is {verb} {obj}",
        "{subj} {verb} {mod}",
    ],
    "action": [
        "the {subj} has been {verb} {mod}",
        "{subj} {verb} to {obj} {mod}",
        "{verb} {subj} {mod}",
    ],
    "info": [
        "the {subj} {verb} {obj} {mod}",
        "{subj} {verb} {obj}",
        "{mod} {subj} {obj}",
    ],
}


class RuleBasedReconstructor:
    """
    Decoding **back-end** (no causal LM): template slot filling → grammatical sentence.

    Used when the generative reconstructor is disabled or unavailable; complements the SBERT lexical
    front-end by interpolating repaired slots into fluent but shallow patterns.
    """

    def reconstruct(self, frame: SemanticFrame) -> str:
        intent = frame.intent if frame.intent in _TEMPLATES else "info"
        templates = _TEMPLATES[intent]
        mod_str = " ".join(frame.modifiers)

        for tpl in templates:
            try:
                sentence = tpl.format(
                    subj=frame.subject or "",
                    verb=frame.verb or "",
                    obj=frame.obj or "",
                    mod=mod_str,
                ).strip()
                sentence = re.sub(r"\s+", " ", sentence).strip()
                if len(sentence.split()) >= 2:
                    return sentence
            except KeyError:
                continue
        parts = [p for p in [frame.subject, frame.verb, frame.obj, mod_str] if p]
        return " ".join(parts)


def _format_receiver_slots_prompt(frame: SemanticFrame) -> str:
    """Human-readable labelled slots for deterministic RX LM decoding."""
    it = _coerce_intent_label(frame.intent)
    sub = (frame.subject or "").strip()
    vb = (frame.verb or "").strip()
    ob = (frame.obj or "").strip()
    mods = "; ".join(m.strip() for m in frame.modifiers if str(m).strip())
    return (
        f"- Speech-act INTENT (never the subject noun): {it}\n"
        f'- SUBJECT NP (optional; use "(empty)" if implicit): {(sub if sub else "(empty)")}\n'
        f'- MAIN VERB (one predicate lemma; "(empty)" if absent): {(vb if vb else "(empty)")}\n'
        f'- OBJECT of that verb ("(empty)" if none): {(ob if ob else "(empty)")}\n'
        f'- MODIFIERS — time/place/manner ONLY ("(empty)" if none): {(mods if mods else "(empty)")}'
    )


class TransformersReconstructor:
    """
    Hugging Face text-generation decoding **back-end**: repaired SemanticFrame → fluent English sentence.

    The encoder-side extractor already commits to slots; HF LM supplies syntax and coherence.
    A stronger lexical RX front-end (Top-k spell + SBERT rerank) typically yields stabler prompts here.

    Checkpoint trade-offs:
      • Qwen2.5-0.5B-Instruct (~1 GB VRAM) — accuracy sweet spot
      • facebook/opt-125m — ultra light
      • gpt2 — emergency fallback cited in legacy experiments

    We always prefer ~/.cache/huggingface/hub caches; downloads happen once then stay local.
    """
    _PROMPT = (
        "Semantic communication RECEIVER.\n\n"
        "You will see five LABELLED semantic slots reconstructed after a noisy bit channel.\n"
        "CRITICAL: Line 1 is INTENT (speech-act: alert / request / state / action / info) — "
        "NOT the grammatical subject and NOT a content verb like report/send.\n"
        "Build exactly ONE English main clause faithful to the labelled roles below.\n\n"
        "AUTHORITATIVE SLOTS (do not swap roles):\n"
        "{slots_block}\n\n"
        "RULES:\n"
        '  • INTENT only sets tone (request→please/imperative; alert→ urgency; info→ neutral statement).\n'
        '  • SUBJECT is the who/what NP; if "(empty)", use impersonal / generic you / passive as appropriate.\n'
        "  • Use exactly ONE main verb from MAIN VERB unless that field is explicitly (empty).\n"
        "  • OBJECT attaches to that same verb; do not fabricate a second event.\n"
        '  • MODIFIERS are adjuncts (time/place/manner) only — never reinterpret them as intent.\n'
        "  • Output ONE English sentence ending with a period.\n\n"
        "Sentence:"
    )

    # 字面层 LLM 信道修复——把 LDPC/Hamming 解码后的乱码当作"带噪英文"输入，
    # 用 LM 先验做字符级纠错。参考：Choi WCL'23 (Channel-Aware LM), Wang'24 (DenoiseLM)。
    # 输入预处理：所有非 ASCII / 非可打印字符替换为 `_`（mask token）→ 让 LLM 显式知道哪里要填。
    _REPAIR_PROMPT = (
        "You are a careful text reconstruction assistant.\n"
        "The English sentence below passed through a noisy bit channel; some characters may be wrong\n"
        "or replaced by `_`. Even when the sentence looks ASCII-clean, scan EVERY word and fix typos\n"
        "(mis-spelled words, missing apostrophes, swapped letters, mis-cased letters, dropped words).\n\n"
        "STRICT OUTPUT RULES (violating ANY of these breaks the scoring):\n"
        "  - Output PLAIN ASCII English ONLY. NO Markdown. NO **bold**. NO *italics*. NO `code`.\n"
        "  - NO backslashes. NEVER write `\\.` or `\\$` — write `.` and `$` directly.\n"
        "  - NO square brackets around content. NO HTML tags.\n"
        "  - PRESERVE original spacing: digits stick to dots ($19.99 NOT $19. 99).\n"
        "  - PRESERVE original casing and word order. Do NOT paraphrase or summarize.\n"
        "  - Preserve numbers, dates, currency, units, proper names, URLs verbatim.\n"
        "  - Replace any `_` mask with the most plausible character/word from English context.\n"
        "  - Do NOT add new facts, new entities, or extra clauses.\n"
        "  - Output ONLY the repaired sentence on one line, no quotes, no prefix, no commentary.\n\n"
        "Examples:\n"
        "  Corrupted: $109.99 (on salei currently or $59.99), Litheli.\n"
        "  Repaired: $109.99 (on sale currently for $59.99), Litheli.\n"
        "  Corrupted: $19.99, plaxablm darectly on D&D Beyond, bryjging Ef$ies$Campaigns to life onlinen\n"
        "  Repaired: $19.99, playable directly on D&D Beyond, bringing Eddie's campaigns to life online.\n"
        "  Corrupted: He w@nts to bvy a n_w c_r next ye_r.\n"
        "  Repaired: He wants to buy a new car next year.\n\n"
        "Corrupted: {noisy}\n"
        "Repaired:"
    )

    # Frame-anchored 修复 prompt — 把已 CRC 校验/已修复的语义帧作为 hint 引导
    # （SemRec '24, DeepSC++ '23）。当字面信号崩塌时，frame 提供"语义骨架"。
    _REPAIR_PROMPT_FRAMED = (
        "You are reconstructing a sentence from a noisy bit channel.\n"
        "You have TWO clues — use BOTH:\n"
        "  (A) Noisy literal text after channel decoding (some chars may be wrong, `_` = unknown).\n"
        "  (B) Authoritative semantic slots (intent | subject | verb | object | modifiers) that\n"
        "      were transmitted with strong CRC protection, so the meaning is reliable.\n\n"
        "TASK: Output ONE English sentence that is faithful to BOTH clues:\n"
        "  - Use the literal surface form of (A) for numbers, names, currency, dates, URLs whenever\n"
        "    they look correct, fixing only obvious typos.\n"
        "  - Use the SLOT meaning of (B) as the structural backbone (who-does-what-to-whom).\n"
        "  - Do NOT introduce new facts beyond what (A) and (B) jointly support.\n"
        "STRICT OUTPUT RULES (violating ANY of these breaks the scoring):\n"
        "  - Output PLAIN ASCII English ONLY. NO Markdown. NO **bold**. NO *italics*. NO `code`.\n"
        "  - NO backslashes. NEVER write `\\.` or `\\$` — write `.` and `$` directly.\n"
        "  - NO square brackets around content. NO HTML tags.\n"
        "  - PRESERVE original spacing: digits stick to dots ($19.99 NOT $19. 99).\n"
        "  - Output ONLY the sentence on one line. No quotes, no prefix, no commentary.\n\n"
        "Example:\n"
        "  (A) Corrupted: $109.99 (on salei currently or $59.99), Litheli.\n"
        "  (B) Slots: info | (empty) | sale | $109.99 | currently $59.99; Litheli\n"
        "  Repaired: $109.99 (on sale currently for $59.99), Litheli.\n\n"
        "  (A) Corrupted: {noisy}\n"
        "  (B) Slots: {frame}\n"
        "  Repaired:"
    )

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        *,
        shared_encoder: "LLMSemanticEncoder | None" = None,
    ):
        self.model_name = model_name
        self._shared_encoder = shared_encoder
        self._pipe = None
        self._loaded = False

    def _get_local_model_path(self) -> str:
        """Resolved HuggingFace Hub cache folder for snapshots."""
        import os
        hf_cache = os.path.expanduser("~/.cache/huggingface/hub/")
        model_id = self.model_name.replace("/", "--")
        return os.path.join(hf_cache, f"models--{model_id}")

    def _model_exists_locally(self) -> bool:
        """Return True if the cached snapshot directory exists."""
        import os
        local_path = self._get_local_model_path()
        return os.path.exists(local_path) and os.path.isdir(local_path)

    def _load(self):
        if self._loaded:
            return self._pipe is not None
        self._loaded = True
        try:
            import torch
            from transformers import pipeline

            # ── 与 Encoder 共享同一条 text-generation pipeline，避免 GPU 上再占一份 1.5B
            #    （否则第二次 pipeline(..., device_map="auto") 极易 OOM，进程直接退出且
            #     往往来不及打印 Python traceback）
            enc = self._shared_encoder
            if enc is not None and enc.model_name == self.model_name:
                if enc._load() and enc._pipe is not None:
                    self._pipe = enc._pipe
                    print(
                        "  [LLM] Reusing Encoder pipeline (one Qwen load in VRAM; repair+reconstruct share it)."
                    )
                    print("  [LLM] Transformer ready (shared)")
                    return True

            if LLM_FORCE_CPU:
                print(f"  [LLM] Loading {self.model_name} (CPU, time-for-space / --llm-cpu) ...")
                self._pipe = pipeline(
                    "text-generation",
                    model=self.model_name,
                    torch_dtype=torch.float32,
                    device=-1,
                    trust_remote_code=True,
                )
                print("  [LLM] Transformer ready")
                return True

            use_cuda = bool(torch.cuda.is_available())

            model_exists = self._model_exists_locally()
            if model_exists:
                print(f"  [LLM] Cache hit for {self.model_name} — loading from disk.")
            else:
                print(f"  [LLM] No cache entry — downloading from the Hub (then cached).")

            if use_cuda:
                try:
                    print(f"  [LLM] Loading {self.model_name} (GPU)...")
                    self._pipe = pipeline(
                        "text-generation",
                        model=self.model_name,
                        torch_dtype=torch.float16,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                    print("  [LLM] Transformer ready")
                    if not model_exists:
                        print("  [LLM] Future runs will reuse this local snapshot.")
                    return True
                except Exception as gpu_error:
                    print(f"  [LLM] GPU load failed: {gpu_error}")
                    print("  [LLM] Retrying on CPU...")

            print(f"  [LLM] Loading {self.model_name} (CPU)...")
            self._pipe = pipeline(
                "text-generation",
                model=self.model_name,
                torch_dtype=torch.float32,
                device=-1,
                trust_remote_code=True,
            )
            print("  [LLM] Transformer ready")
            if not model_exists:
                print("  [LLM] Future runs will reuse this local snapshot.")
            return True
        except Exception as e:
            print(f"  [LLM] Model unavailable: {e}")
            print("  [LLM] Falling back to rule-based reconstructor")
            return False

    def reconstruct(self, frame: SemanticFrame) -> str:
        if not self._load():
            return RuleBasedReconstructor().reconstruct(frame)
        # 极稀疏帧（只剩 intent，且 ≤1 个 token 的内容词）→ 让 LLM 不要硬造细节
        # 走规则模板（至少把 intent + 仅有的内容词拼成短句，不会幻觉无关情节）
        content_tokens = []
        for fld in (frame.subject, frame.verb, frame.obj):
            if fld and fld.strip():
                content_tokens.extend(fld.strip().split())
        for m in frame.modifiers or []:
            if m and m != _WIRE_EMPTY:
                content_tokens.extend(str(m).strip().split())
        if len(content_tokens) <= 1:
            rb = RuleBasedReconstructor().reconstruct(frame)
            return rb if rb.strip() else (frame.intent or "info")
        prompt = self._PROMPT.format(slots_block=_format_receiver_slots_prompt(frame))
        try:
            # pad_token fallback to eos if needed
            pad_id = None
            if hasattr(self._pipe.tokenizer, 'pad_token_id') and self._pipe.tokenizer.pad_token_id is not None:
                pad_id = self._pipe.tokenizer.pad_token_id
            elif hasattr(self._pipe.tokenizer, 'eos_token_id') and self._pipe.tokenizer.eos_token_id is not None:
                pad_id = self._pipe.tokenizer.eos_token_id

            kwargs = {
                "max_new_tokens": 64,
                "do_sample": False,
                "top_k": None,
                "top_p": None,
                "temperature": None,
                "return_full_text": True,
                # 阻断 0.5B 在 OOV 槽词上的退化重复生成
                # （e.g. ``Wariehkje, mmlockd, mmlockd, mmlockd, ...``）
                "repetition_penalty": 1.3,
                "no_repeat_ngram_size": 4,
            }
            if pad_id is not None:
                kwargs["pad_token_id"] = pad_id

            out = self._pipe(prompt, **kwargs)
            generated = out[0]["generated_text"]
            result = generated[len(prompt):].strip()
            result = result.split("\n")[0].strip().strip('"\'')
            # 二级保险：若仍出现 ≥3 次连续重复，降级到规则模板
            if _has_degenerate_repetition(result):
                return RuleBasedReconstructor().reconstruct(frame)
            return result if result else RuleBasedReconstructor().reconstruct(frame)
        except Exception as e:
            print(f"  [LLM] Inference failure: {e}")
            return RuleBasedReconstructor().reconstruct(frame)

    @staticmethod
    def _mask_corrupt_chars(s: str) -> str:
        """把非 ASCII / 非可打印字节替换为 ``_``——给 LLM 一个明确的 fill-mask 信号
        （DenoiseLM '24, NoiseToken '24 都用类似 mask 显式定位损坏位置）。
        """
        if not s:
            return s
        out_chars = []
        for c in s:
            o = ord(c)
            if 32 <= o < 127 or c in ("\t",):
                out_chars.append(c)
            else:
                out_chars.append("_")
        return "".join(out_chars)

    @staticmethod
    def _sanitize_repair_output(s: str) -> str:
        """去掉 LLM 修复输出里的 **装饰符号**——它们对 BLEU 是毁灭性的：
        每个 ``\\.`` / ``*currently*`` / ``**$19.99**`` / 空格污染都能把 4-gram 整片断掉。

        参考：BLEU n-gram 严重依赖字面对齐（Papineni 2002）；BERTScore/SBERT
        对这些装饰几乎不敏感（Zhang ICLR'20），所以单看选择器看不出问题，
        必须在 sanitize 之后再喂评估器才能让 BLEU 涨回应有水平。
        """
        import re
        if not s:
            return s
        out = s
        # 1) markdown 粗体 / 斜体 / 中划线（保留内容；mask `_` 不被误删）
        out = re.sub(r"\*\*\s*([^*\n]+?)\s*\*\*", r"\1", out)        # **bold**
        out = re.sub(r"(?<!\w)\*\s*([^*\n]+?)\s*\*(?!\w)", r"\1", out)  # *italic*
        out = re.sub(r"~~\s*([^~\n]+?)\s*~~", r"\1", out)             # ~~strike~~
        out = re.sub(r"`+([^`\n]+?)`+", r"\1", out)                    # `code`
        # 2) 反斜杠转义：``\.``  ``\$``  ``\!`` 等还原
        out = re.sub(r"\\([\.\$\!,\?\(\)\[\]\{\}\"\'\-:;])", r"\1", out)
        # 3) 数字小数点 / 小数空格："19. 99" -> "19.99"，"$ 19.99" -> "$19.99"
        out = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", out)
        out = re.sub(r"\$\s+(\d)", r"$\1", out)
        # 4) 方括号包裹：``[D&D Beyond]`` -> ``D&D Beyond``（保留 ref 里没有方括号的那种风格）
        out = re.sub(r"\[([^\[\]\n]+)\]", r"\1", out)
        # 5) 中文/全角标点 + 智能引号 → 半角（少量混入时清理）
        _PUNCT_MAP = {
            "\uff0c": ",", "\u3002": ".", "\uff1a": ":", "\uff1b": ";",
            "\uff01": "!", "\uff1f": "?",
            "\u201c": '"', "\u201d": '"',          # left/right double quote
            "\u2018": "'", "\u2019": "'",          # left/right single quote
            "\u2013": "-", "\u2014": "-",          # en-dash / em-dash
            "\u00a0": " ",                              # nbsp
        }
        for _src, _dst in _PUNCT_MAP.items():
            out = out.replace(_src, _dst)
        # 6) 多空格归一
        out = re.sub(r"[ \t]{2,}", " ", out).strip()
        return out

    def repair_noisy_text(
        self,
        noisy_text: str,
        *,
        ref_len_hint: int | None = None,
        frame_hint: str | None = None,
    ) -> str:
        """LLM 字面修复 — 用语言模型先验把"信道乱码"修回近似原文。

        Args:
            noisy_text: LDPC/Hamming 解码后的带噪文本。
            ref_len_hint: 可选；用于估算输出 token 预算。
            frame_hint: 可选；语义帧的 ``intent | subject | verb | obj | mods`` 字符串。
                提供时走 ``_REPAIR_PROMPT_FRAMED``——参考 SemRec '24 / DeepSC++ '23 的"双线索"重建。

        返回失败安全：异常 / 退化重复 / 过长输出 → 直接回传 ``noisy_text``，
        所以 G3 best-of 始终保留 LDPC 候选 → **G3 ≥ LDPC** 由构造保证。
        """
        if not (noisy_text or "").strip():
            return noisy_text or ""
        if not self._load() or self._pipe is None:
            return noisy_text
        # mask 非 ASCII，LLM fill-mask 风格
        clean_input = self._mask_corrupt_chars(noisy_text.replace("\n", " ").replace("\r", " "))

        if frame_hint and frame_hint.strip():
            prompt = self._REPAIR_PROMPT_FRAMED.format(
                noisy=clean_input, frame=frame_hint.strip()
            )
        else:
            prompt = self._REPAIR_PROMPT.format(noisy=clean_input)
        # 让 max_new_tokens 略大于输入长度，足够容纳同长度修复输出
        # 注意：BPE/sentencepiece tokenizer 一般 1 token ~ 3-4 字符，所以 ``len(input)`` 字符
        # 大约对应 ``len(input)/3`` token；这里按"字符数"乘小系数限制 token 上限即可。
        # 之前用 1.6× 太松，导致即便短句 LLM 也会去填 80~160 token，单次 GPU 推理 2-3s。
        budget = max(32, min(160, int(len(clean_input) * 0.45) + 12))
        if ref_len_hint is not None:
            budget = max(budget, min(160, int(ref_len_hint * 0.45) + 12))
        try:
            pad_id = None
            if hasattr(self._pipe.tokenizer, "pad_token_id") and self._pipe.tokenizer.pad_token_id is not None:
                pad_id = self._pipe.tokenizer.pad_token_id
            elif hasattr(self._pipe.tokenizer, "eos_token_id") and self._pipe.tokenizer.eos_token_id is not None:
                pad_id = self._pipe.tokenizer.eos_token_id

            kwargs = {
                "max_new_tokens": budget,
                "do_sample": False,
                "top_k": None,
                "top_p": None,
                "temperature": None,
                "return_full_text": True,
                "repetition_penalty": 1.10,
                "no_repeat_ngram_size": 6,
            }
            if pad_id is not None:
                kwargs["pad_token_id"] = pad_id

            out = self._pipe(prompt, **kwargs)
            generated = out[0]["generated_text"]
            result = generated[len(prompt):].strip()
            # 取第一行，去前后引号；去掉模型常见的 "Repaired:" 前缀
            result = result.split("\n")[0].strip().strip('"\'')
            for prefix in ("Repaired:", "REPAIRED:", "repaired:"):
                if result.startswith(prefix):
                    result = result[len(prefix):].strip().strip('"\'')
            if not result:
                return noisy_text
            if _has_degenerate_repetition(result):
                return noisy_text
            # 防过度重写：输出长度若膨胀到原文 4× 以上，多半在编故事，回退
            if len(result) > max(80, len(clean_input) * 4):
                return noisy_text
            # 装饰符号清洗（markdown / 反斜杠转义 / 数字间空格 ...）— 对 BLEU 贡献最大
            return self._sanitize_repair_output(result)
        except Exception as e:
            print(f"  [LLM-Repair] Inference failure: {e}")
            return noisy_text


# ══════════════════════════════════════════════
# Integrated LLM semantic modem
# ══════════════════════════════════════════════

class LLMSemanticSystem:
    """
    End-to-end LLM semantic modem.

      TX : … ──► compact ──► **整帧 SCv3 五槽（容忍 magic + 槽 CRC16 + 长度冗余 + 槽体复制 K×）+ CRC32**
             （仍兼容 SCv2 / UTF‑8 ``pipe`` 旧载荷；``whole_frame_tx=False`` → 逐槽比特）
      CH : LDPC + BPSK + AWGN + BP 软译码（``AWGNChannel``）
      RX : 槽 CRC16 通过 → 槽内容直接采纳；CRC32 通过 → 全帧规范化；否则只对未通过 CRC 的槽走闭集/Top‑k + SBERT
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        use_llm: bool = True,
        *,
        whole_frame_tx: bool = True,
        frame_crc32: bool = True,
        closed_slot_repair: bool = True,
        slot_replication: int = 1,
    ):
        self.encoder = LLMSemanticEncoder(model_name)
        self.rule_recon = RuleBasedReconstructor()
        self.llm_recon = (
            TransformersReconstructor(model_name, shared_encoder=self.encoder)
            if use_llm
            else None
        )
        self.whole_frame_tx = whole_frame_tx
        self.frame_crc32 = frame_crc32
        self.closed_slot_repair = closed_slot_repair
        # ≥1：槽体复制因子；K=1 关闭，K=3 在 LDPC 残留误码下提供字节级位多数表决
        self.slot_replication = max(1, int(slot_replication))

    def release_llm_weights(self) -> None:
        """释放 Qwen pipeline 与 RX 侧引用，腾出 GPU；多信道连跑时应在每个信道 G3 结束后调用。

        下一轮 ``transmit`` 会重新 ``_load()``（以时间换显存峰值）。
        """
        rec = self.llm_recon
        enc = self.encoder
        try:
            if rec is not None:
                rec._pipe = None
                rec._loaded = False
            if enc is not None:
                enc._pipe = None
                enc._loaded = False
                enc._frame_cache.clear()
        except Exception:
            pass
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def repair_text(
        self,
        noisy_text: str,
        *,
        ref_len_hint: int | None = None,
        frame_hint: str | None = None,
    ) -> str:
        """对外接口：LLM 字面修复 LDPC/Hamming 解码出的乱码文本。

        ``frame_hint`` 提供时走 frame-anchored 双线索 prompt（SemRec '24）。
        无 LLM 或加载失败时直接回传 ``noisy_text``，**G3 best-of 不会因 repair 失败而比 LDPC 更差**。
        """
        if self.llm_recon is None:
            return noisy_text or ""
        return self.llm_recon.repair_noisy_text(
            noisy_text or "", ref_len_hint=ref_len_hint, frame_hint=frame_hint,
        )

    def _text_to_bits(self, text: str) -> np.ndarray:
        bits = []
        for ch in text:
            bits.extend(int(b) for b in format(ord(ch) & 0xFF, "08b"))
        return np.array(bits, dtype=int)

    def _bits_to_text(self, bits: np.ndarray) -> str:
        chars = []
        for i in range(0, len(bits) - 7, 8):
            chars.append(chr(int("".join(str(b) for b in bits[i:i+8]), 2) & 0xFF))
        return "".join(chars)

    def transmit(self, text: str, channel) -> dict:
        """
        compact → 信道 → 槽位修复 → 句子重建。

        **整帧模式（默认 SCv3）**：五槽经 SCv3（容忍 magic + 槽 CRC16 + 长度冗余 + 槽体复制 K×）+ CRC32 经信道。
        每个槽位独立校验：CRC16 通过的槽**直接采纳原值**；CRC16 失败的槽走闭集 Top‑k + SBERT 重排修复。
        **逐槽模式**：与旧版一致，每字段 UTF‑8 比特单独 ``transmit_bits``。
        """
        frame = self.encoder.encode(text)
        compact = frame.to_compact()
        comp_ratio = len(compact) / len(text) if text else 1.0

        transmitted_tokens = wire_fields_loose(compact)

        crc_ok = False
        total_bit_errors = 0
        total_bits_tx = 0
        wire_kind: str | None = None
        slot_ok: list[bool] = [False] * 5

        if self.whole_frame_tx:
            fields_wire = list(transmitted_tokens)
            while len(fields_wire) < 5:
                fields_wire.append(_WIRE_EMPTY)
            fields_wire = fields_wire[:5]

            body = _pack_binary_five_slots_v3(
                fields_wire, repetition=self.slot_replication
            )
            if self.frame_crc32:
                crc_val = zlib.crc32(body) & 0xFFFFFFFF
                payload = body + crc_val.to_bytes(_FRAME_CRC_SIZE, "big")
            else:
                payload = body

            bits_tx = _bytes_to_bits(payload)
            total_bits_tx = len(bits_tx)
            bits_rx = channel.transmit_bits(bits_tx)
            total_bit_errors = int(np.sum(bits_tx != bits_rx))
            raw_rx = _bits_to_bytes(bits_rx)

            if self.frame_crc32 and len(raw_rx) >= _FRAME_CRC_SIZE:
                body_rx = raw_rx[:-_FRAME_CRC_SIZE]
                crc_tail = raw_rx[-_FRAME_CRC_SIZE:]
                expected_crc = zlib.crc32(body_rx) & 0xFFFFFFFF
                got_crc = int.from_bytes(crc_tail, "big")
                crc_ok = expected_crc == got_crc
            else:
                crc_ok = False
                body_rx = raw_rx

            noisy_tokens, slot_ok, wire_kind = _decode_whole_frame_body(body_rx)
            # 溢出恢复：低 SNR 下长度字段被破坏 → 全部字节落进 slot 0，其它槽全空。
            # 把 slot 0 当作噪声 compact，从「帧词∪域词」多次子串扫描出干净词，按结构回填。
            if (
                self.closed_slot_repair
                and not crc_ok
                and not any(slot_ok)
                and len(noisy_tokens[0]) > 30
                and all((noisy_tokens[i] or "").strip() in {"", _WIRE_EMPTY} for i in range(1, 5))
            ):
                rich_lex = _derive_closed_lexicon_from_segments([noisy_tokens[0]])
                hits = _scan_all_clean_tokens(noisy_tokens[0], rich_lex, max_results=6)
                if hits:
                    intent_hit = next((w for w in hits if w in _KNOWN_INTENTS), "info")
                    rest = [w for w in hits if w != intent_hit][:4]
                    new_tokens = [intent_hit, _WIRE_EMPTY, _WIRE_EMPTY, _WIRE_EMPTY, _WIRE_EMPTY]
                    if len(rest) >= 1:
                        new_tokens[2] = rest[0]  # verb 优先（最易承担语义）
                    if len(rest) >= 2:
                        new_tokens[3] = rest[1]  # obj
                    if len(rest) >= 3:
                        new_tokens[1] = rest[2]  # subject
                    if len(rest) >= 4:
                        new_tokens[4] = ";".join(rest[3:])
                    noisy_tokens = new_tokens
                    wire_kind = (wire_kind or "binary_v3") + "+spill_recovered"
            noisy_compact_str = "|".join(noisy_tokens)

            # CRC32 全帧通过：信任所有槽，仅做规范化
            if crc_ok:
                repaired_compact = SemanticFrame.from_compact(noisy_compact_str).to_compact()
                repaired_tokens = wire_fields_loose(repaired_compact)
                slot_ok = [True] * 5
            else:
                # 仅对 slot CRC 未通过的槽位走闭集修复；通过的槽直接采纳原值
                closed_lex: frozenset | None = None
                if self.closed_slot_repair:
                    closed_lex = _derive_closed_lexicon_from_segments(noisy_tokens)
                    if len(closed_lex) < _CLOSED_LEXICON_MIN_TOKENS:
                        closed_lex = None
                repaired_all = _repair_frame_slots(
                    noisy_tokens, closed_lexicon=closed_lex, use_robust=True
                )
                # 若任何槽通过了 slot CRC，则尊重原值，避免被前端「过度纠正」。
                if any(slot_ok):
                    repaired_tokens = [
                        noisy_tokens[i] if slot_ok[i] else repaired_all[i]
                        for i in range(5)
                    ]
                else:
                    repaired_tokens = repaired_all
                repaired_compact = "|".join(repaired_tokens)
        else:
            noisy_tokens = []
            for token in transmitted_tokens:
                bits_tx = self._text_to_bits(token)
                total_bits_tx += len(bits_tx)

                bits_rx = channel.transmit_bits(bits_tx)
                total_bit_errors += int(np.sum(bits_tx != bits_rx))

                noisy_token = self._bits_to_text(bits_rx)
                noisy_tokens.append(noisy_token)

            closed_lex = None
            if self.closed_slot_repair:
                closed_lex = _derive_closed_lexicon_from_segments(noisy_tokens)
                if len(closed_lex) < _CLOSED_LEXICON_MIN_TOKENS:
                    closed_lex = None
            repaired_tokens = _repair_frame_slots(
                noisy_tokens, closed_lexicon=closed_lex, use_robust=True
            )
            repaired_compact = "|".join(repaired_tokens)

        noisy_compact = "|".join(noisy_tokens)
        repaired_frame = SemanticFrame.from_compact(repaired_compact)

        ber = total_bit_errors / total_bits_tx if total_bits_tx > 0 else 0.0

        if self.llm_recon is not None:
            reconstructed = self.llm_recon.reconstruct(repaired_frame)
            recon_mode = "LLM"
        else:
            reconstructed = self.rule_recon.reconstruct(repaired_frame)
            recon_mode = "Rule"

        return {
            "original": text,
            "semantic_frame": asdict(frame),
            "compact_tx": compact,
            "tokens_tx": transmitted_tokens,
            "bits_tx": total_bits_tx,
            "compression_ratio": comp_ratio,
            "noisy_tokens": noisy_tokens,
            "noisy_compact": noisy_compact,
            "crc_ok": crc_ok,
            "whole_frame_tx": self.whole_frame_tx,
            "frame_crc32": self.frame_crc32 if self.whole_frame_tx else False,
            "slot_replication": self.slot_replication if self.whole_frame_tx else 1,
            "slot_ok": list(slot_ok),
            "wire_kind": wire_kind,
            "ber": ber,
            "repaired_tokens": repaired_tokens,
            "repaired_compact": repaired_compact,
            "repaired_frame": asdict(repaired_frame),
            "reconstructed": reconstructed,
            "recon_mode": recon_mode,
            "bits_traditional": len(text) * 8,
        }
