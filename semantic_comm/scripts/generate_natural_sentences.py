#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用大模型批量生成「通用自然语言」评测句 —— 面向语义通信 5-slot 实验语料。

设计目标
  · 覆盖面广：日常/办公/出行/健康/家居等，不绑单一领域
  · 句式多样：陈述、礼貌请求、轻度提醒、中性信息混搭
  · 长度适中：约 8–28 个英文词（便于比特量与抽帧稳定）
  · 避免：百科问答题、谜语、专名堆砌、列表/引号包裹的多句输出

依赖：torch, transformers（与仓库 LLM 链路一致）

用法（在 semantic_comm 目录下）::

  python -X utf8 scripts/generate_natural_sentences.py -n 200 \\
    --out data/generated_general_en.txt

  # 提速：一次请求生成多句（推荐 12~24，约 10× 快于逐句）
  python -X utf8 scripts/generate_natural_sentences.py -n 3000 --chunk 16 --model Qwen/Qwen2.5-1.5B-Instruct

  # 换更小模型 + 贪心解码（最快，句子较雷同可调高 temperature）
  python -X utf8 scripts/generate_natural_sentences.py -n 500 --chunk 20 --temperature 0.55

  # 可选：同一进程内 OpenAI 兼容 API（需环境变量 OPENAI_BASE_URL / OPENAI_API_KEY）
  python -X utf8 scripts/generate_natural_sentences.py -n 100 --backend openai --model gpt-4o-mini
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
import time
from pathlib import Path

# 以 semantic_comm 为根，便于与 experiment 共用相对路径
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# 每次生成给一个「视角提示」，扩大话题分散度（通用性）
_ANGLE_HINTS = [
    "ordinary workplace or schedule",
    "weather or seasons in daily life",
    "local transport, traffic, or commute",
    "home utilities: power, water, heating, or appliances",
    "health or clinic visit in plain language",
    "school or learning situation",
    "shopping or package delivery",
    "outdoor activity or mild weather safety",
    "consumer electronics behaving normally or oddly",
    "family routine or neighborly courtesy",
    "food storage or kitchen safety",
    "travel plans or hotel check-in style info",
    "pet or garden care",
    "public facility hours or closure notice tone",
    "mild civic reminder (quiet hours, recycling)",
]


def _word_count(s: str) -> int:
    return len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", s or ""))


def _clean_one_line(raw: str) -> str:
    """从模型输出里抽出一句纯英文。"""
    s = (raw or "").strip()
    # 去掉常见前缀
    for prefix in ("Sentence:", "Output:", "Answer:", "Sure,", "Here is", "Here’s", "Here's"):
        if s.lower().startswith(prefix.lower()):
            s = s[len(prefix) :].strip()
            if s.startswith(":"):
                s = s[1:].strip()
    # 只取第一段（遇到换行截断）
    s = s.splitlines()[0].strip()
    # 去掉首尾引号与多余括号
    s = s.strip('"“”' "'" "''")
    s = re.sub(r"^\(+|\)+$", "", s).strip()
    # 去掉行首编号 "1." / "- "
    s = re.sub(r"^\d+[\.\)]\s*", "", s)
    s = re.sub(r"^[-*]\s+", "", s)
    return s


def _is_acceptable(s: str, *, wc_min: int, wc_max: int) -> bool:
    if not s or len(s) < 12:
        return False
    wc = _word_count(s)
    if not (wc_min <= wc <= wc_max):
        return False
    low = s.lower()
    if s.count("?") >= 2:  # 尽量避免多问答体
        return False
    if low.startswith(("which ", "who ", "what ", "when ", "where ", "why ", "how many ", "how much ")):
        return False
    if "trivia" in low or "riddle" in low:
        return False
    return True


def _make_user_prompt(angle: str) -> str:
    return (
        "Write exactly ONE English sentence for a semantic communication research benchmark.\n\n"
        "Hard rules:\n"
        "• 8–28 words, one finite clause or two short clauses joined cleanly; must end with . ! or ?\n"
        "• General everyday language; the situation must be ordinary and relatable worldwide.\n"
        "• Mix styles across generations: state a fact, make a polite request, give a mild heads-up, "
        "or convey neutral operational info.\n"
        "• Do NOT write trivia quizzes, riddles, math puzzles, or encyclopedia-style questions.\n"
        "• Prefer common nouns; avoid long sequences of proper names, numbers, or acronyms.\n"
        "• Output ONLY that single sentence — no quotes, no labels, no bullet list, no second sentence.\n\n"
        f"Perspective hint (loose; do not name this hint in the sentence): {angle}.\n"
        "Your sentence:"
    )


def _make_batch_prompt(k: int, angles: list[str]) -> str:
    """一次生成 k 句；angles 长度应为 k，用于分散话题。"""
    theme_lines = "\n".join(f"{i + 1}. loosely inspired by: {a}" for i, a in enumerate(angles))
    return (
        f"Write exactly {k} DISTINCT English sentences for a semantic communication benchmark.\n\n"
        "Hard rules — each sentence must satisfy ALL of:\n"
        "• 8–28 words; grammatically complete; end with . ! or ?\n"
        "• General everyday language; ordinary situations relatable worldwide.\n"
        "• Vary speech acts: facts, polite requests, mild warnings, neutral operational info.\n"
        "• NO trivia quizzes, riddles, math puzzles, or encyclopedia-style questions.\n"
        "• Prefer common nouns; avoid stacks of proper names, long digit chains, or acronyms.\n"
        "• Every line must be about a different everyday micro-topic (no near-duplicates).\n\n"
        "Loose perspective seeds (do not copy these phrases verbatim into every line):\n"
        f"{theme_lines}\n\n"
        "Output format — STRICT:\n"
        f"Number each line as 1. ... 2. ... ... {k}. ... (exactly {k} lines).\n"
        "One sentence per line. No preamble, no markdown, no blank lines between items."
    )


def _parse_numbered_batch(text: str) -> list[str]:
    """从批量输出里拆出编号行。"""
    out: list[str] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^\s*(\d+)\s*[\.\)]\s*(.+)$", line)
        if m:
            out.append(_clean_one_line(m.group(2)))
    return out


def _estimate_batch_max_tokens(chunk: int, per_sentence_budget: int) -> int:
    return min(4096, max(320, int(per_sentence_budget * chunk * 1.35 + 64)))


def _load_hf_pipe(model_name: str):
    import torch
    from transformers import pipeline

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    device_kw = {"device_map": "auto"} if use_cuda else {"device": -1}
    print(f"[Gen] Loading {model_name} ({'GPU' if use_cuda else 'CPU'})...")
    pipe = pipeline(
        "text-generation",
        model=model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
        **device_kw,
    )
    print("[Gen] Ready.")
    return pipe


def _generate_hf_raw(
    pipe,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "return_full_text": False,
    }
    if temperature > 0:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
    out = pipe(prompt, **kwargs)
    return (out[0]["generated_text"] if out else "") or ""


def _generate_hf_one(pipe, prompt: str, *, max_new_tokens: int, temperature: float, top_p: float) -> str:
    return _clean_one_line(_generate_hf_raw(pipe, prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p))


def _generate_openai_one(
    model: str,
    prompt: str,
    *,
    temperature: float,
    max_tokens: int,
) -> str:
    return _clean_one_line(_generate_openai_raw(model, prompt, temperature=temperature, max_tokens=max_tokens))


def _generate_openai_raw(
    model: str,
    prompt: str,
    *,
    temperature: float,
    max_tokens: int,
) -> str:
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("pip install openai 并设置 OPENAI_API_KEY") from e

    base_url = os.environ.get("OPENAI_BASE_URL")
    client = OpenAI(base_url=base_url) if base_url else OpenAI()
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (r.choices[0].message.content or "").strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="用大模型生成通用英文评测句（语义通信语料）")
    ap.add_argument("-n", "--num", type=int, default=100, help="目标句数（去重后可能略少）")
    ap.add_argument(
        "--out",
        default=str(_ROOT / "data" / "generated_general_en.txt"),
        help="输出 .txt：一行一句 UTF-8",
    )
    ap.add_argument(
        "--jsonl",
        default=None,
        metavar="PATH",
        help="可选：同时写 JSONL，每行 {\"text\":..., \"angle\":...}",
    )
    ap.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HF 模型 id 或 openai 模型名（与 --backend 配合）",
    )
    ap.add_argument(
        "--backend",
        choices=("hf", "openai"),
        default="hf",
        help="hf=本地/HF transformers；openai=OpenAI 兼容 API",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--word-min", type=int, default=8)
    ap.add_argument("--word-max", type=int, default=28)
    ap.add_argument("--temperature", type=float, default=0.85, help=">0 采样；0 为贪心（多样性差）")
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--max-retries", type=int, default=4, help="单句不合格时的最大重试")
    ap.add_argument(
        "--chunk",
        type=int,
        default=12,
        help="每轮向模型请求生成的条数。1=最慢、质量最稳；12~24 通常快一个数量级（单次前向多句）。",
    )
    ap.add_argument(
        "--batch-max-tokens",
        type=int,
        default=None,
        help="批量模式下的 max_new_tokens；默认按句数自动估算",
    )
    ap.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="每次 API 调用后休眠秒数（防 OpenAI 限速）",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pipe = None
    if args.backend == "hf":
        pipe = _load_hf_pipe(args.model)

    seen: set[str] = set()
    rows: list[tuple[str, str]] = []

    t0 = time.time()

    # ── 批量模式：一次生成多句（提速主路径） ─────────────────────────
    if args.chunk > 1:
        batch_attempts = 0
        max_batch = max(300, args.num * 6 // args.chunk)
        while len(rows) < args.num and batch_attempts < max_batch:
            batch_attempts += 1
            need = args.num - len(rows)
            k = min(args.chunk, need + max(2, args.chunk // 3))
            angles = [rng.choice(_ANGLE_HINTS) for _ in range(k)]
            prompt = _make_batch_prompt(k, angles)
            max_tok = args.batch_max_tokens or _estimate_batch_max_tokens(k, args.max_new_tokens)
            try:
                if args.backend == "hf":
                    assert pipe is not None
                    raw = _generate_hf_raw(
                        pipe,
                        prompt,
                        max_new_tokens=max_tok,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    )
                else:
                    raw = _generate_openai_raw(
                        args.model,
                        prompt,
                        temperature=args.temperature,
                        max_tokens=min(8192, max_tok + 128),
                    )
            except Exception as e:
                print(f"[Gen] batch error: {e}")
                continue

            sents = _parse_numbered_batch(raw)
            if len(sents) < max(1, k // 2):
                print(f"[Gen] warning: batch got only {len(sents)}/{k} lines; consider --batch-max-tokens")

            for i, sent in enumerate(sents):
                angle = angles[i] if i < len(angles) else "batch"
                key = re.sub(r"\s+", " ", sent.strip().lower())
                ok = _is_acceptable(sent, wc_min=args.word_min, wc_max=args.word_max)
                if ok and key not in seen:
                    seen.add(key)
                    rows.append((sent.strip(), angle))
                    print(f"  [{len(rows)}/{args.num}] ({_word_count(sent)} w) {sent[:88]}{'…' if len(sent) > 88 else ''}")
                    if len(rows) >= args.num:
                        break

            if args.sleep > 0:
                time.sleep(args.sleep)

    # ── 逐句模式：--chunk 1 ───────────────────────────────────────────
    else:
        pbar = 0
        while len(rows) < args.num and pbar < args.num * (args.max_retries + 2):
            pbar += 1
            angle = rng.choice(_ANGLE_HINTS)
            prompt = _make_user_prompt(angle)
            try:
                if args.backend == "hf":
                    assert pipe is not None
                    sent = _generate_hf_one(
                        pipe,
                        prompt,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    )
                else:
                    sent = _generate_openai_one(
                        args.model,
                        prompt,
                        temperature=args.temperature,
                        max_tokens=min(160, args.max_new_tokens + 64),
                    )
            except Exception as e:
                print(f"[Gen] error: {e}")
                continue

            key = re.sub(r"\s+", " ", sent.strip().lower())
            ok = _is_acceptable(sent, wc_min=args.word_min, wc_max=args.word_max)
            if ok and key not in seen:
                seen.add(key)
                rows.append((sent.strip(), angle))
                print(f"  [{len(rows)}/{args.num}] ({_word_count(sent)} w) {sent[:88]}{'…' if len(sent) > 88 else ''}")
            if args.sleep > 0:
                time.sleep(args.sleep)

    with open(out_path, "w", encoding="utf-8") as f:
        for sent, _ in rows:
            f.write(sent + "\n")

    if args.jsonl:
        jl = Path(args.jsonl)
        jl.parent.mkdir(parents=True, exist_ok=True)
        import json as _json
        with open(jl, "w", encoding="utf-8") as f:
            for sent, angle in rows:
                f.write(_json.dumps({"text": sent, "angle_hint": angle}, ensure_ascii=False) + "\n")

    dt = time.time() - t0
    print(f"\n[Gen] Wrote {len(rows)} sentences → {out_path} ({dt:.1f}s)")
    if len(rows) < args.num:
        print(f"[Gen] Warning: got fewer than target ({len(rows)} < {args.num}); "
              "try higher --max-retries, larger model, or relax --word-min/--word-max")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
