"""
源端语义噪声（pre‑channel corruption）—— 模拟真实业务里 OCR / ASR / IoT 文本输入的笔误、
同义替换与内容词丢失。

定位：与 ``channel_kind`` 的比特域噪声**正交**。
- 比特噪声攻击「字节正确性」 → 对**两类系统都有结构性破坏**，传统 UTF‑8 在残损 BER 下还能
  保留多数字符，而 LLM 的紧凑帧反被打散，比特噪声并非 LLM 的擅长域。
- 源端语义噪声攻击「源文本表面形式」 → **传统数字只能比特透传残损形式**，输出仍是错字句；
  LLM 编码器/重建器是预训练 LM，对笔误/同义/省略具有原生鲁棒性，能把语义先「规范化」再发，
  这是经典语义通信优势的可量化场景，也是与传统数字最容易拉开差距的位置。

三种模式（可单独开启或叠加）：

* ``typo``       —— 字符级编辑（替换 / 插入 / 删除），仿 OCR 与键盘笔误。
* ``paraphrase`` —— 内容词同义替换（小词典覆盖项目语料），仿口语化与同义改写。
* ``dropout``    —— 内容词随机丢失，仿 ASR 漏识 / IoT 残缺日志。

接口约定：``apply_source_noise(text, kind, rate, *, rng) -> str``。
所有函数确定性依赖 ``rng``，以便对三组系统注入**相同的源端噪声**进行公平对比。
"""

from __future__ import annotations

import re
import string
from typing import Optional

import numpy as np


# 仅扰动 alphabetic；保留数字 / 标点结构便于阅读
_ASCII_LOWER = string.ascii_lowercase
_ASCII_UPPER = string.ascii_uppercase

# 极简同义词表（覆盖项目语料；可按需扩展）
_SYNONYMS: dict[str, list[str]] = {
    "warehouse": ["depot", "storage facility", "store"],
    "depot": ["warehouse"],
    "gate": ["door", "entrance"],
    "door": ["gate"],
    "unlocked": ["open", "unsecured"],
    "locked": ["secured", "shut"],
    "overnight": ["all night", "through the night"],
    "tonight": ["this evening"],
    "meeting": ["session", "appointment", "conference"],
    "rescheduled": ["moved", "postponed", "shifted"],
    "moved": ["rescheduled"],
    "postponed": ["rescheduled", "delayed"],
    "monday": ["mon", "the start of next week"],
    "tuesday": ["tue", "the next day"],
    "kitchen": ["pantry", "galley"],
    "lights": ["lamps", "bulbs"],
    "turn": ["switch", "flip"],
    "off": ["off"],
    "on": ["on"],
    "lab": ["laboratory"],
    "technicians": ["engineers", "staff"],
    "stored": ["saved", "kept", "archived"],
    "backup": ["redundant", "spare"],
    "logs": ["records", "journals"],
    "redundant": ["spare", "secondary"],
    "blade": ["rack"],
    "server": ["machine", "node", "host"],
    "telemetry": ["sensor data", "metrics"],
    "archive": ["save", "store", "keep"],
    "before": ["by", "ahead of"],
    "patient": ["person", "individual"],
    "needs": ["requires"],
    "requires": ["needs"],
    "speaker": ["presenter"],
    "alert": ["warning", "notice"],
    "warning": ["alert"],
    "report": ["notify", "tell"],
    "send": ["transmit", "deliver"],
    "the": ["the"],
    "is": ["is"],
    "has": ["has"],
    "been": ["been"],
}

# 不动词（不替换 / 不丢弃，避免句法失稳）
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "if", "is", "are", "was", "were",
        "be", "been", "being", "to", "of", "for", "on", "in", "at", "by", "with",
        "from", "as", "this", "that", "these", "those", "it", "its", "his", "her",
        "their", "they", "we", "you", "he", "she", "i",
    }
)


def _rand_alpha(rng: np.random.Generator, upper: bool) -> str:
    table = _ASCII_UPPER if upper else _ASCII_LOWER
    return table[int(rng.integers(0, len(table)))]


def apply_typo_noise(text: str, p_char: float = 0.10, *, rng: Optional[np.random.Generator] = None) -> str:
    """
    字符级笔误：每个 alpha 字符按概率 ``p_char`` 触发一次编辑操作（``sub`` / ``ins`` / ``del``）。

    输出仍是合法 ASCII 文本，**LLM 编码器可凭上下文识别原词**；
    传统系统则比特透传这些「错字」字符，无法恢复语义。
    """
    rng = rng or np.random.default_rng()
    out: list[str] = []
    for ch in text:
        if ch.isalpha() and rng.random() < p_char:
            op = rng.choice(["sub", "ins", "del"])
            if op == "sub":
                out.append(_rand_alpha(rng, ch.isupper()))
            elif op == "ins":
                out.append(ch)
                out.append(_rand_alpha(rng, False))
            else:
                # del：跳过
                pass
        else:
            out.append(ch)
    return "".join(out)


def apply_paraphrase_noise(
    text: str, p_word: float = 0.30, *, rng: Optional[np.random.Generator] = None
) -> str:
    """
    内容词同义替换：以概率 ``p_word`` 把命中同义词表的词替换为同义词。

    传统：表面字符串改变 → SBERT/BERTScore 与原文偏离；
    LLM Semantic：编码器把同义词回收到 canonical 槽位（domain vocab），重建后接近原句。
    """
    rng = rng or np.random.default_rng()
    tokens = re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
    out_tokens: list[str] = []
    for tok in tokens:
        if not tok or not tok[0].isalpha():
            out_tokens.append(tok)
            continue
        low = tok.lower()
        if low in _STOPWORDS:
            out_tokens.append(tok)
            continue
        if rng.random() < p_word and low in _SYNONYMS:
            choices = [c for c in _SYNONYMS[low] if c != low]
            if choices:
                pick = choices[int(rng.integers(0, len(choices)))]
                # 简单大小写还原
                if tok[0].isupper():
                    pick = pick[:1].upper() + pick[1:]
                out_tokens.append(pick)
                continue
        out_tokens.append(tok)
    return "".join(out_tokens)


def apply_word_dropout(
    text: str, p_word: float = 0.15, *, rng: Optional[np.random.Generator] = None
) -> str:
    """
    内容词随机丢失：以概率 ``p_word`` 删除非停用词，仿 ASR 漏识。

    传统输出残缺字符串；LLM 重建器借常识 / 上下文补足，仍可生成完整句。
    """
    rng = rng or np.random.default_rng()
    parts = re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
    out: list[str] = []
    last_was_dropped = False
    for tok in parts:
        if tok and tok[0].isalpha():
            if tok.lower() in _STOPWORDS:
                out.append(tok)
                last_was_dropped = False
                continue
            if rng.random() < p_word:
                last_was_dropped = True
                continue
            out.append(tok)
            last_was_dropped = False
        else:
            # 处理被丢词留下的多余空格（保持单一空白）
            if last_was_dropped and tok.isspace() and out and out[-1].isspace():
                continue
            out.append(tok)
    s = "".join(out)
    # 多空格合一
    return re.sub(r"\s+", " ", s).strip()


def apply_source_noise(
    text: str,
    kind: str,
    rate: float,
    *,
    rng: Optional[np.random.Generator] = None,
) -> str:
    """统一入口：``kind ∈ {none, typo, paraphrase, dropout}``，``rate`` 为相应概率。"""
    if not text or kind == "none" or rate <= 0:
        return text
    if kind == "typo":
        return apply_typo_noise(text, p_char=rate, rng=rng)
    if kind == "paraphrase":
        return apply_paraphrase_noise(text, p_word=rate, rng=rng)
    if kind == "dropout":
        return apply_word_dropout(text, p_word=rate, rng=rng)
    raise ValueError(f"unknown source_noise kind={kind!r}")
