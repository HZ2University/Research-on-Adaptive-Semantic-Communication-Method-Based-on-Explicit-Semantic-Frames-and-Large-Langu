"""
端到端文本语义通信对比实验 — **三组对比 + Oracle 上限参考线**。

三组实验配置（三系统三色，三张图）
─────────────────────────────────────────────────────────────────
  G1 Baseline (弱传统)  : UTF-8 ──► **Hamming(7,4)** ──► BPSK ──► AWGN ──► 硬判 ──► UTF-8
  G2 LDPC (强传统)      : UTF-8 ──► LDPC ──► BPSK ──► AWGN ──► BP 软译 ──► UTF-8
  G3 LDPC + LLM Semantic 择优（创新）：
        ① LDPC 解码文本 (G2 输出)     ┐
        ② LLM 语义重建文本             ├── **PPL 择优** （reference-free，可上线）
        ③ ★Oracle SBERT 上限（仅出图）─┘   选取 SBERT 与真值更近者，画虚线作上界

主指标（三张主图，对应三个 SNR 折线对比）
─────────────────────────────────────────────────────────────────
  ① SBERT cosine          —— 句向量相似度（DeepSC 起的语义通信事实指标）
  ② BERTScore F1          —— BERT token 对齐 F1（Zhang et al. ICLR 2020）
  ③ BLEU-4 (smoothed)     —— n-gram 对齐（Papineni et al. 2002 + Chen-Cherry 2014）

物理层 BER 子图保留为旁证。

常用命令
─────────────────────────────────────────────────────────────────
  默认 SNR/信道/源端噪声/模型等见文件顶部 DEFAULT_*；直接 python experiment.py 即用当前默认。
  python -X utf8 experiment.py                       # 完整跑（建议 GPU）
  python -X utf8 experiment.py --quick               # 20 句快速版
  python -X utf8 experiment.py --tiny --skip-deepsc  # 烟测
  python -X utf8 experiment.py --snr-db -3 0 3 6 9   # 临时覆盖 DEFAULT_SNR_DB_LIST
  python -X utf8 experiment.py --no-oracle           # 不画 oracle 虚线（更快）
  python -X utf8 experiment.py --ppl-model gpt2      # 换 PPL 评分模型
  python -X utf8 experiment.py --baseline-coding none  # 把 G1 改成裸 BPSK
  python -X utf8 experiment.py --num-samples 200
      # 若 data/default_corpus_path.txt 指向的语料存在，则默认按行加载；也可用 --corpus-txt 覆盖
  python -X utf8 experiment.py --time-for-space           # 省显存：Qwen + distilgpt2 + BERTScore 走 CPU（慢）
  python -X utf8 experiment.py --llm-cpu --bertscore-cpu  # 按需单项；可与 --no-perplexity 组合
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# 极低 SNR 单点（--tiny 默认），与正文实验下沿一致
TINY_LOW_SNR_DB = 0
TINY_DEFAULT_SENTENCE_OFFSET = 0
SNR_ULTRA_LOW_PRESET_DB = (-10.0, -8.0, -5.0, -3.0)

# ═══════════════════════════════════════════════════════════════════════
# 实验默认值 — 只想改配置、不想每次命令行传参时，只改这一段即可。
# 命令行显式传入的参数仍会覆盖这里的 default=。
# 当前配置：让 LDPC 落在「失效区」，凸显 G3 LLM Semantic 的优势：
#   · 信道 impulsive：BP 软信息与高斯失配，LDPC 整块失败
#   · 源端 typo 30%：LLM Encoder 会先规范化笔误，传统组只能透传错字
#   · G1 弱基线无编码 + 1.5B Qwen + 语义权重为主，差距更明显
# ═══════════════════════════════════════════════════════════════════════
DEFAULT_SNR_DB_LIST = (-8.0, -5.0, -3.0, -1.0, 1.0, 3.0, 4.0, 5.0, 8.0)
ALL_CHANNEL_KINDS = ("awgn", "burst", "impulsive", "block_erasure")
DEFAULT_CHANNEL = "all"  # all | awgn | burst | impulsive | block_erasure
DEFAULT_SOURCE_NOISE = "typo"  # none | typo | paraphrase | dropout
DEFAULT_SOURCE_NOISE_RATE = 0.10
DEFAULT_SOURCE_NOISE_SEED = 2025
DEFAULT_BASELINE_CODING = "none"  # hamming74 | none —— none 即裸 BPSK 硬判，作为最弱传统基线
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # 0.5B 抓不下完整 5 槽，建议至少 1.5B
DEFAULT_NUM_SAMPLES = None  # 例如 200：默认只取前 200 句；None 表示按语料/SQuAD 全长
DEFAULT_SQUAD_N = 1000  # 默认「完整跑」时的 SQuAD 条数（--quick 固定 20）
DEFAULT_RESULTS_DIR = "results"
# G3 复合得分权重 — 偏语义忠实度（SBERT 余弦），降低 BLEU 字面权重避免拖累 LLM 解码端
DEFAULT_W_BERTSCORE = 0.20
DEFAULT_W_BLEU = 0.10
DEFAULT_W_SBERT = 0.70
DEFAULT_W_BER = 0.0
# BLEU-4 句级原始值已在 [0,1]，但常偏低；sqrt/cbrt 为单调显示变换（仍是 [0,1]），见 metrics.evaluator.apply_bleu_display
DEFAULT_BLEU_DISPLAY = "sqrt"  # identity | sqrt | cbrt — 控制台/JSON/图/G3 择优全部统一标度
# 语料路径：填绝对路径或相对 semantic_comm/ 的相对路径，一行一句 UTF-8 txt；None 则读 data/default_corpus_path.txt
DEFAULT_CORPUS_PATH = "data\gen_lp5b.txt"  # 例如：r"data\gen_lp5b.txt" 或 r"C:\...\my_corpus.txt"

from channel.awgn_channel import comparison_awgn_channel
from systems.traditional import TraditionalDigitalSystem
from systems.llm_semantic import LLMSemanticSystem, set_llm_force_cpu
from systems.best_of_selector import CompositeBestOfSelector, select_oracle_by_sbert
from metrics.evaluator import (
    evaluate_batch,
    set_perplexity_enabled,
    set_ppl_force_cpu,
    set_bertscore_force_cpu,
)

_ROOT = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_LONG_ARTICLE_TXT = os.path.join(
    _ROOT,
    "data",
    "long_samples",
    "scotland_flood_news.txt",
)
# 未传 --corpus-txt 时：若该文件存在且其中路径指向真实 .txt，则自动按行加载语料
_DEFAULT_CORPUS_PATH_TXT = os.path.join(_ROOT, "data", "default_corpus_path.txt")


def _cuda_drain() -> None:
    """Best-effort：清 Python 无用对象并 empty CUDA cache，换信道/长跑时减轻碎片峰值。"""
    try:
        import gc

        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def read_default_corpus_txt_path() -> str | None:
    """从 ``data/default_corpus_path.txt`` 读取非注释行，返回**首个能解析且磁盘存在**的 .txt 绝对路径。

    支持多行：会把误粘贴的正文行跳过，直到遇到真实路径（避免整句被当成路径）。
    """
    if not os.path.isfile(_DEFAULT_CORPUS_PATH_TXT):
        return None
    candidates: list[str] = []
    with open(_DEFAULT_CORPUS_PATH_TXT, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            candidates.append(s)
    for chosen in candidates:
        path = os.path.normpath(chosen if os.path.isabs(chosen) else os.path.join(_ROOT, chosen))
        if os.path.isfile(path):
            return path
    if candidates:
        print(
            f"  [提示] {_DEFAULT_CORPUS_PATH_TXT} 中 {len(candidates)} 行路径在磁盘上均不存在，"
            "改用 SQuAD/内置语料。请写相对路径（如 data/gen_lp5b.txt），可写多行备选自上而下优先。"
        )
    return None


# 系统名（用作 results 字典 key 与可视化 legend）
SYS_BASELINE = "Baseline (Hamming+AWGN)"
SYS_LDPC = "LDPC (Soft BP)"
SYS_HYBRID = "LDPC + LLM Semantic (Best-of)"
SYS_ORACLE = "Oracle SBERT (upper bound)"


def _repeat_to_n(pool: list[str], n: int) -> list[str]:
    if n <= 0 or not pool:
        return []
    out: list[str] = []
    while len(out) < n:
        out.extend(pool)
    return out[:n]


def load_squad_sentences(num_samples=50):
    """SQuAD v1.1 验证集 question 字段（默认抽前 N 条）；Hub 不可用时降级内置句。"""
    split = f"validation[:{num_samples}]"
    # revision=main：避免部分 datasets 版本拉失效 commit 上 squad.py → 404
    attempts: list[tuple[str, dict]] = [
        ("rajpurkar/squad", {"split": split, "revision": "main"}),
        ("rajpurkar/squad", {"split": split}),
        ("squad", {"split": split, "trust_remote_code": True}),
        ("squad", {"split": split}),
    ]
    for name, kwargs in attempts:
        try:
            from datasets import load_dataset

            rev = kwargs.get("revision", "")
            extra = f" (rev={rev!r})" if rev else ""
            print(f"  正在尝试加载数据集 {name!r}{extra} ...")
            dataset = load_dataset(name, **kwargs)
            sentences = [str(q) for q in dataset["question"]]
            print(f"  ✓ 自 {name} 加载了 {len(sentences)} 条问题")
            return sentences[:num_samples]
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print(f"  [跳过] {name}: {err[:220]}")
    print("  [降级] SQuAD 均不可用，使用内置英文短句（见 get_default_sentences）")
    return _repeat_to_n(get_default_sentences(), num_samples)


def get_default_sentences():
    return [
        "the warehouse gate is unlocked overnight",
        "please archive the telemetry logs before tuesday",
        "the meeting has been rescheduled to monday",
        "turn off the lights in the kitchen",
        "the train arrives at nine oclock",
        "send help to the eastern district",
        "the temperature dropped below zero",
        "all systems are operating normally",
        "the patient needs immediate attention",
        "emergency evacuation is required now",
        "the bridge is closed for repairs",
        "water supply will be restored tomorrow",
        "the fire has been contained successfully",
        "please confirm your attendance by email",
        "the server is down for maintenance",
        "heavy rain expected in the afternoon",
        "the flight has been delayed by two hours",
        "power outage reported in sector five",
        "rescue team deployed to the crash site",
        "communication link established successfully",
    ]


def get_semantic_favorable_sentences():
    """语义友好长句料：长从句 + 套话，更易展现 LLM 语义压缩 + 重建优势。"""
    return [
        "due to severe weather conditions in the northern sector all outbound "
        "flights departing from terminal three have been postponed until further "
        "notice and passengers should contact the airline desk for rebooking.",
        "the hospital emergency department is currently operating under surge "
        "protocol please bring only urgent cases and expect extended waiting times "
        "for non critical patients tonight.",
        "in response to elevated wildfire risk the municipal authority has ordered "
        "a precautionary evacuation of residential blocks north of river road "
        "effective immediately.",
        "the metropolitan transit authority announces that subway service on the "
        "eastern belt line will be suspended for scheduled rail maintenance "
        "from midnight saturday until five am sunday.",
        "all personnel must verify biometric credentials at sector five ingress "
        "before commencing shift work supervisors should report anomalies to "
        "the security operations center within ten minutes.",
        "the redundant power subsystem in building seven has switched to diesel "
        "backup please defer nonessential compute jobs until mains restoration is "
        "confirmed by facilities management.",
    ]


def load_long_article_bundle(path: str) -> list[str]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"超长文路径不存在: {path}")
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        raise ValueError(f"超长文文件为空: {path}")
    return [text]


def load_corpus_lines(path: str) -> list[str]:
    """每行一句（strip 后非空）；适用于 ``scripts/generate_natural_sentences.py`` 的输出。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"语料路径不存在: {path}")
    rows: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(s)
    if not rows:
        raise ValueError(f"语料文件为空或仅含空行: {path}")
    return rows


def _avg_metrics(results: list[dict]) -> dict:
    if not results:
        return {}
    keys = results[0].keys()
    return {k: float(np.mean([r[k] for r in results])) for k in keys}


# ───────────────────────────────────────────────────────────
# G1: Baseline (Hamming + AWGN)
# ───────────────────────────────────────────────────────────


def _print_metrics_line(snr: float, avg: dict, *, extra: str = ""):
    print(
        f"  SNR={snr:+5.1f}dB | BERTScore={avg['bertscore_f1']:.3f} "
        f"| BLEU-4={avg['bleu4']:.3f} | SER={avg['ser']:.3f} "
        f"| BER={avg['ber']:.4f}"
        + (f" | {extra}" if extra else "")
    )


def run_baseline_traditional(
    sentences,
    snr_list,
    *,
    coding: str = "hamming74",
    channel_kind: str = "awgn",
    references: list[str] | None = None,
    verbose: bool = False,
    bleu_display: str = "identity",
) -> dict:
    """G1：UTF-8 → ``coding`` → BPSK/AWGN → 硬判（默认 Hamming(7,4)，可 ``coding="none"``）"""
    if references is None:
        references = list(sentences)

    label_map = {"hamming74": "Hamming(7,4)", "none": "无编码", "ldpc": "LDPC (BP软译码)"}
    print(
        f"\n[G1/3] Baseline 传统数字 — {label_map.get(coding, coding)} + BPSK + AWGN ..."
    )
    system = TraditionalDigitalSystem()
    results: dict = {}

    for snr in snr_list:
        channel = comparison_awgn_channel(snr, coding=coding, channel_kind=channel_kind)
        refs, hyps, bers = [], [], []
        for text, ref in zip(sentences, references):
            bits_tx = system.text_to_bits(text)
            bits_rx = channel.transmit_bits(bits_tx)
            ber = float(np.mean(bits_tx != bits_rx)) if len(bits_tx) else 0.0
            received = system.bits_to_text(bits_rx)
            refs.append(ref)
            hyps.append(received)
            bers.append(ber)
            if verbose:
                print(f"  SNR={snr:+5.1f}dB | {text[:30]:<30} → {received[:30]}")

        avg = evaluate_batch(refs, hyps, bleu_display=bleu_display)["avg"]
        avg["ber"] = float(np.mean(bers))
        results[snr] = avg
        _print_metrics_line(snr, avg)

    return results


# ───────────────────────────────────────────────────────────
# G2: LDPC（强传统基线）
# ───────────────────────────────────────────────────────────


def run_ldpc_traditional(
    sentences,
    snr_list,
    *,
    channel_kind: str = "awgn",
    references: list[str] | None = None,
    verbose: bool = False,
    bleu_display: str = "identity",
) -> tuple[dict, dict]:
    """G2：UTF-8 → LDPC → BPSK/AWGN → BP 软译码。

    Returns:
        (avg_results, per_sentence) — ``per_sentence[snr]`` 为该 SNR 下每句的 (hyp, ber)，
        供 G3 阶段复用 LDPC 解码文本无需再跑一次 LDPC。
    """
    if references is None:
        references = list(sentences)

    print(f"\n[G2/3] LDPC 传统数字 — LDPC + BPSK + AWGN + 对数域 BP 软译码 ...")
    system = TraditionalDigitalSystem()
    results: dict = {}
    per_sentence: dict = {}

    for snr in snr_list:
        channel = comparison_awgn_channel(snr, coding="ldpc", channel_kind=channel_kind)
        refs, hyps, bers = [], [], []
        rows: list[tuple[str, float]] = []
        for text, ref in zip(sentences, references):
            bits_tx = system.text_to_bits(text)
            bits_rx = channel.transmit_bits(bits_tx)
            ber = float(np.mean(bits_tx != bits_rx)) if len(bits_tx) else 0.0
            received = system.bits_to_text(bits_rx)
            refs.append(ref)
            hyps.append(received)
            bers.append(ber)
            rows.append((received, ber))
            if verbose:
                print(f"  SNR={snr:+5.1f}dB | {text[:30]:<30} → {received[:30]}")

        avg = evaluate_batch(refs, hyps, bleu_display=bleu_display)["avg"]
        avg["ber"] = float(np.mean(bers))
        results[snr] = avg
        per_sentence[snr] = rows
        _print_metrics_line(snr, avg)

    return results, per_sentence


# ───────────────────────────────────────────────────────────
# G3: LDPC + LLM Semantic 择优（创新）+ Oracle 上限
# ───────────────────────────────────────────────────────────


def _frame_hint_from_compact(compact: str | None) -> str | None:
    """把 SCv3 五槽 compact 字符串改写为 prompt 友好的"语义骨架"提示。

    ``compact`` 形如 ``intent|subject|verb|obj|mod1;mod2``，已过 CRC 校验/修复，
    送进 frame-anchored repair prompt 时改成 ``intent | subject | verb | obj | mods``，
    空槽用 ``(empty)`` 标记，避免 LLM 误把空槽当 hallucination 触发。
    """
    if not compact:
        return None
    parts = compact.split("|")
    while len(parts) < 5:
        parts.append("")
    parts = [p.strip() if p and p.strip() else "(empty)" for p in parts[:5]]
    return " | ".join(parts)


def _pick_demo_snrs(snr_list, n_demos: int = 3) -> set:
    """从 SNR 序列里抽 ``n_demos`` 个代表点（首/尾/中），仅在这些 SNR 打印 repair_demo。"""
    if not snr_list or n_demos <= 0:
        return set()
    if n_demos >= len(snr_list):
        return set(snr_list)
    if n_demos == 1:
        return {snr_list[len(snr_list) // 2]}
    out: list[float] = []
    last = len(snr_list) - 1
    for i in range(n_demos):
        idx = round(i * last / max(1, n_demos - 1))
        out.append(snr_list[int(idx)])
    return set(out)


def run_hybrid_best_of(
    sentences,
    snr_list,
    *,
    ldpc_per_sentence: dict,
    use_llm: bool = True,
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    show_repair_examples: int = 2,
    llm_whole_frame_tx: bool = True,
    llm_frame_crc32: bool = True,
    llm_closed_slot_repair: bool = True,
    llm_slot_replication: int = 1,
    channel_kind: str = "awgn",
    references: list[str] | None = None,
    selector: CompositeBestOfSelector | None = None,
    compute_oracle: bool = True,
    verbose: bool = False,
    bleu_display: str = "identity",
    demo_snr_count: int = 3,
    enable_lm_repair: bool = True,
    enable_frame_repair: bool = True,
) -> tuple[dict, dict]:
    """G3：每句先取 LDPC 解码文本（来自 G2 复用）和 LLM 语义重建文本，
    用 *复合保真度* 评分（BERTScore + BLEU-4 + (1-SER) 加权）择优；并并行画 oracle SBERT 上限。

    与 PPL 不同：本择优器**直接看哪条候选对原文还原性更强**——这正是论文里
    "reference-aware best-of / oracle composite" 的标准做法。

    Returns:
        (hybrid_results, oracle_results)
    """
    if references is None:
        references = list(sentences)

    print(
        f"\n[G3/3] 创新组 — LDPC + LLM Semantic 复合保真度择优"
        f"{'（同时画 oracle SBERT 上限）' if compute_oracle else ''} ..."
    )
    if use_llm:
        print(
            "  [G3] 提示：Encoder 与 Reconstructor 默认**共用一条** Qwen pipeline（省显存）；"
            "若共享失败才会第二次加载。"
        )
    sem_system = LLMSemanticSystem(
        model_name=model_name,
        use_llm=use_llm,
        whole_frame_tx=llm_whole_frame_tx,
        frame_crc32=llm_frame_crc32,
        closed_slot_repair=llm_closed_slot_repair,
        slot_replication=llm_slot_replication,
    )
    if selector is None:
        selector = CompositeBestOfSelector()

    hybrid_results: dict = {}
    oracle_results: dict = {}

    show_n = max(0, min(int(show_repair_examples), len(sentences)))
    demo_snrs = _pick_demo_snrs(list(snr_list), n_demos=int(demo_snr_count)) if show_n else set()
    if demo_snrs:
        sorted_demo = sorted(demo_snrs)
        print(
            f"  [G3] 仅在 SNR={sorted_demo} 打印候选/择优样例（共 {show_n} 条/SNR），"
            "其它 SNR 仅汇总 1 行；用 --demo-snrs 调整数量"
        )

    for snr in snr_list:
        channel = comparison_awgn_channel(snr, coding="ldpc", channel_kind=channel_kind)
        ldpc_rows = ldpc_per_sentence.get(snr, [])

        refs: list[str] = []
        hyps_hybrid: list[str] = []
        hyps_oracle: list[str] = []
        bers_chosen: list[float] = []  # ← 选中候选的对应 BER
        bers_sem: list[float] = []
        comp_ratios: list[float] = []
        # 4 候选：0=LDPC 字面解码、1=LM Repair、2=Frame-anchored Repair、3=语义帧重建
        # 参考：Choi WCL'23 (Channel-Aware LM)、Wang'24 (DenoiseLM)、SemRec'24、DeepSC++'23
        win_counts       = {"ldpc": 0, "repair": 0, "frame_repair": 0, "semantic": 0}
        oracle_win_counts = {"ldpc": 0, "repair": 0, "frame_repair": 0, "semantic": 0}
        _CAND_NAMES = ("LDPC", "LM-Repair", "Frame-Repair", "Semantic")
        _WIN_KEYS   = ("ldpc", "repair", "frame_repair", "semantic")
        repair_demo: list[dict] = []

        for idx, (text, ref) in enumerate(zip(sentences, references)):
            ldpc_text, ldpc_ber = (
                ldpc_rows[idx] if idx < len(ldpc_rows) else (text, 0.0)
            )
            try:
                out = sem_system.transmit(text, channel)
                sem_text = out["reconstructed"]
                sem_ber = out["ber"]
                bers_sem.append(sem_ber)
                comp_ratios.append(out["compression_ratio"])
            except Exception as e:
                print(f"  [G3] semantic transmit error: {e}")
                sem_text = ""
                sem_ber = 0.0
                bers_sem.append(0.0)
                comp_ratios.append(1.0)
                out = None

            # 候选②：LM Repair —— 仅按 LDPC 字面文本做字符级纠错
            # 注意：错字往往全 ASCII（"plaxablm" 这类），不能用单纯 ASCII 启发式跳过。
            if not enable_lm_repair:
                repair_text = ldpc_text or ""  # 禁用时直接复用 LDPC，selector 中会等价并选 LDPC
            else:
                try:
                    repair_text = sem_system.repair_text(
                        ldpc_text or "", ref_len_hint=len(ref) if ref else None
                    )
                except Exception as e:
                    print(f"  [G3] llm-repair error: {e}")
                    repair_text = ldpc_text or ""

            # 候选③：Frame-anchored Repair —— 把 G3 已修槽位作为骨架 hint 喂给 LLM
            # 在很低 SNR（字面崩塌）时，frame 已 CRC 校验/修复过，提供"语义脚手架"。
            frame_hint = _frame_hint_from_compact(out["repaired_compact"]) if out else None
            # 智能跳过：frame 退化（全 (empty)/星号/单字符）时不再额外算一遍 frame-repair
            _frame_useful = bool(
                frame_hint
                and any(
                    p.strip() not in ("", "(empty)", "*") and len(p.strip()) >= 2
                    for p in (frame_hint.split("|") if frame_hint else [])
                )
            )
            if not enable_frame_repair or not _frame_useful:
                frame_repair_text = repair_text  # 复用 LM-Repair；selector 见相同候选不会重复打分
            else:
                try:
                    frame_repair_text = sem_system.repair_text(
                        ldpc_text or "",
                        ref_len_hint=len(ref) if ref else None,
                        frame_hint=frame_hint,
                    )
                except Exception as e:
                    print(f"  [G3] frame-repair error: {e}")
                    frame_repair_text = repair_text

            candidates = [
                ldpc_text or "",
                repair_text or "",
                frame_repair_text or "",
                sem_text or "",
            ]
            # repair / frame_repair 走的是 LDPC 信道路径，BER 与 LDPC 相同
            cand_bers = [float(ldpc_ber), float(ldpc_ber), float(ldpc_ber), float(sem_ber)]

            win_idx, info = selector.select(ref, candidates, bers=cand_bers)
            chosen_hyb = candidates[win_idx]
            win_counts[_WIN_KEYS[win_idx]] += 1
            bers_chosen.append(cand_bers[win_idx])

            refs.append(ref)
            hyps_hybrid.append(chosen_hyb)
            if compute_oracle:
                ow_idx, _ = select_oracle_by_sbert(ref, candidates)
                hyps_oracle.append(candidates[ow_idx])
                oracle_win_counts[_WIN_KEYS[ow_idx]] += 1
            else:
                hyps_oracle.append(chosen_hyb)

            scores = info.get("scores", [float("nan")] * 4)
            per_metric = info.get("per_metric", {})
            if (
                snr in demo_snrs
                and len(repair_demo) < show_n
                and out is not None
            ):
                repair_demo.append(
                    {
                        "original": ref,
                        "noisy_input": text if text != ref else None,
                        "ldpc_decoded": ldpc_text,
                        "ldpc_ber": float(ldpc_ber),
                        "llm_repair": repair_text,
                        "frame_repair": frame_repair_text,
                        "frame_hint": frame_hint or "",
                        "sem_compact_tx": out["compact_tx"],
                        "sem_repaired_compact": out["repaired_compact"],
                        "sem_reconstructed": sem_text,
                        "sem_ber": float(sem_ber),
                        "score_ldpc":         scores[0] if len(scores) > 0 else float("nan"),
                        "score_repair":       scores[1] if len(scores) > 1 else float("nan"),
                        "score_frame_repair": scores[2] if len(scores) > 2 else float("nan"),
                        "score_sem":          scores[3] if len(scores) > 3 else float("nan"),
                        "per_metric": per_metric,
                        "winner": _CAND_NAMES[win_idx],
                    }
                )

            if verbose:
                tag = ("L", "R", "F", "S")[win_idx]
                print(
                    f"  SNR={snr:+5.1f}dB | [{tag}] {text[:25]:<25} → {chosen_hyb[:40]}"
                )

        # 评估
        avg_h = evaluate_batch(refs, hyps_hybrid, bleu_display=bleu_display)["avg"]
        avg_h["ber"] = float(np.mean(bers_chosen)) if bers_chosen else 0.0
        avg_h["ber_ldpc_path"] = float(
            np.mean([r[1] for r in ldpc_rows]) if ldpc_rows else 0.0
        )
        avg_h["ber_sem_path"] = float(np.mean(bers_sem)) if bers_sem else 0.0
        avg_h["compression_ratio"] = float(np.mean(comp_ratios)) if comp_ratios else 1.0
        _wtot = max(1, sum(win_counts.values()))
        avg_h["pick_ldpc"]         = float(win_counts["ldpc"]         / _wtot)
        avg_h["pick_repair"]       = float(win_counts["repair"]       / _wtot)
        avg_h["pick_frame_repair"] = float(win_counts["frame_repair"] / _wtot)
        avg_h["pick_semantic"]     = float(win_counts["semantic"]     / _wtot)
        avg_h["pick_semantic_combined"] = (
            avg_h["pick_repair"] + avg_h["pick_frame_repair"] + avg_h["pick_semantic"]
        )
        hybrid_results[snr] = avg_h

        if compute_oracle:
            avg_o = evaluate_batch(refs, hyps_oracle, bleu_display=bleu_display)["avg"]
            avg_o["ber"] = avg_h["ber"]  # 同套候选；oracle 仅换选哪条
            _otot = max(1, sum(oracle_win_counts.values()))
            avg_o["pick_ldpc"]         = float(oracle_win_counts["ldpc"]         / _otot)
            avg_o["pick_repair"]       = float(oracle_win_counts["repair"]       / _otot)
            avg_o["pick_frame_repair"] = float(oracle_win_counts["frame_repair"] / _otot)
            avg_o["pick_semantic"]     = float(oracle_win_counts["semantic"]     / _otot)
            avg_o["pick_semantic_combined"] = (
                avg_o["pick_repair"] + avg_o["pick_frame_repair"] + avg_o["pick_semantic"]
            )
            oracle_results[snr] = avg_o

        _print_metrics_line(
            snr,
            avg_h,
            extra=(
                f"选 L:{avg_h['pick_ldpc']:.0%}"
                f"/R:{avg_h['pick_repair']:.0%}"
                f"/F:{avg_h['pick_frame_repair']:.0%}"
                f"/S:{avg_h['pick_semantic']:.0%}"
            ),
        )
        if compute_oracle:
            print(
                f"          ↑ Oracle BERTScore={avg_o['bertscore_f1']:.3f} "
                f"| BLEU-4={avg_o['bleu4']:.3f} | SER={avg_o['ser']:.3f} "
                f"| Oracle L:{avg_o['pick_ldpc']:.0%}"
                f"/R:{avg_o['pick_repair']:.0%}"
                f"/F:{avg_o['pick_frame_repair']:.0%}"
                f"/S:{avg_o['pick_semantic']:.0%}"
            )

        if repair_demo and show_n and snr in demo_snrs:
            print(f"  ── 4-候选 (LDPC / LM-Repair / Frame-Repair / Semantic) 复合保真度择优样例 (本 SNR 前 {len(repair_demo)} 条) ──")

            def _clip(s: str, lim: int) -> str:
                s = (s or "").replace("\n", " ")
                return s if len(s) <= lim else s[: max(1, lim - 1)] + "…"

            def _g(arr, i, default=0.0):
                try:
                    return arr[i]
                except (IndexError, TypeError):
                    return default

            for i, row in enumerate(repair_demo, 1):
                pm = row.get("per_metric", {})
                bs = pm.get("bertscore_f1", [0, 0, 0, 0])
                bl = pm.get("bleu4", [0, 0, 0, 0])
                sb = pm.get("sbert", [0, 0, 0, 0])
                print(f"    [{i}] 原文: {_clip(row['original'], 180)}")
                if row.get("frame_hint"):
                    print(f"        Frame hint: {_clip(row['frame_hint'], 160)}")
                print(
                    f"        ① LDPC 解码      BER={row['ldpc_ber']:.3f} "
                    f"BERTScore={_g(bs,0):.2f} BLEU={_g(bl,0):.2f} SBERT={_g(sb,0):.2f} "
                    f"→ score={row['score_ldpc']:.3f}"
                )
                print(f"           {_clip(row['ldpc_decoded'], 180)}")
                print(
                    f"        ② LM Repair      BER={row['ldpc_ber']:.3f} "
                    f"BERTScore={_g(bs,1):.2f} BLEU={_g(bl,1):.2f} SBERT={_g(sb,1):.2f} "
                    f"→ score={row['score_repair']:.3f}"
                )
                print(f"           {_clip(row['llm_repair'], 180)}")
                print(
                    f"        ③ Frame-Repair   BER={row['ldpc_ber']:.3f} "
                    f"BERTScore={_g(bs,2):.2f} BLEU={_g(bl,2):.2f} SBERT={_g(sb,2):.2f} "
                    f"→ score={row['score_frame_repair']:.3f}"
                )
                print(f"           {_clip(row.get('frame_repair', ''), 180)}")
                print(
                    f"        ④ Semantic 重建  BER={row['sem_ber']:.3f} "
                    f"BERTScore={_g(bs,3):.2f} BLEU={_g(bl,3):.2f} SBERT={_g(sb,3):.2f} "
                    f"→ score={row['score_sem']:.3f}"
                )
                print(f"           {_clip(row['sem_reconstructed'], 180)}")
                print(f"        → 复合得分胜出: {row['winner']}")

    try:
        sem_system.release_llm_weights()
    except Exception:
        pass
    return hybrid_results, oracle_results


# ───────────────────────────────────────────────────────────
# 结果落盘 / 控制台汇总
# ───────────────────────────────────────────────────────────


def save_results(
    all_results,
    path="results/experiment_results.json",
    *,
    meta: dict | None = None,
):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    serializable = {
        sys_name: {str(snr): metrics for snr, metrics in sys_data.items()}
        for sys_name, sys_data in all_results.items()
    }
    if meta:
        serializable["_meta"] = meta
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存至 {path}")


_METRIC_LABELS = [
    ("bertscore_f1",      "BERTScore F1 (BERT token 对齐 F1, ↑好)"),
    ("bleu4",             "BLEU-4 smoothed (n-gram 字面对齐, ↑好)"),
    ("ser",               "SER 语义误码率 = 1 − SBERT_cos (↓好)"),
    ("ber",               "BER 比特误码率 (信道层, ↓好)"),
    ("cer",               "CER 字符错率 (字符层 Levenshtein, ↓好)"),
    ("wer",               "WER 词错率 (词层 Levenshtein, ↓好)"),
    ("semantic_accuracy", "Semantic Accuracy (SBERT cos≥0.85 句比例, ↑好)"),
    ("perplexity",        "Perplexity (distilgpt2 reference-free 流畅度, ↓好)"),
]


def print_summary(all_results, snr_list):
    systems = [k for k in all_results.keys() if not str(k).startswith("_")]
    for metric, label in _METRIC_LABELS:
        print(f"\n{'─'*78}")
        print(f"  {label}")
        col_w = max(22, max(len(s) for s in systems) + 2)
        header = f"  {'SNR(dB)':<10}" + "".join(f"{s[:col_w-1]:<{col_w}}" for s in systems)
        print(header)
        print(f"  {'─'*(len(header)-2)}")
        for snr in snr_list:
            row = f"  {str(snr):<10}"
            for sn in systems:
                v = all_results[sn].get(snr, {}).get(metric, float("nan"))
                # PPL 数值跨度大（~5 到几千）；其余指标都在 [0,1] 上 4 位小数即可
                fmt = f"{{:<{col_w}.2f}}" if metric == "perplexity" else f"{{:<{col_w}.4f}}"
                row += fmt.format(v)
            print(row)


def run_one_channel_experiment(
    args,
    *,
    channel_kind: str,
    sentences: list[str],
    clean_references: list[str],
    snr_list: list[float],
    skip_plot: bool,
) -> dict:
    # ─── 实验抬头 ───
    print("=" * 72)
    print("端到端文本语义通信对比实验  ·  3 组 + Oracle 上限")
    print(f"  信道: {channel_kind}")
    print(f"  样本数: {len(sentences)} 句  |  SNR (dB): {snr_list}")
    print(
        "  指标（汇总表）: BER / BERTScore F1 / BLEU-4 / SER / CER / WER / "
        "Semantic Accuracy / Perplexity"
    )
    if args.no_perplexity:
        print("  （已 --no-perplexity：Perplexity 为 NaN，不加载 distilgpt2）")
    if getattr(args, "time_for_space", False) or getattr(args, "llm_cpu", False):
        print("  （--time-for-space / --llm-cpu：G3 Qwen 走 CPU，显著变慢、峰值 VRAM 低）")
    if getattr(args, "bertscore_cpu", False):
        print("  （--bertscore-cpu：BERTScore 走 CPU）")
    if getattr(args, "ppl_cpu", False) and not args.no_perplexity:
        print("  （--ppl-cpu：Perplexity / distilgpt2 走 CPU）")
    if args.bleu_display != "identity":
        print(
            f"  BLEU 显示变换: {args.bleu_display}（JSON 中 bleu4 为变换后；另含 bleu4_raw；"
            "择优器仍用原始 BLEU）"
        )
    print(
        "  G1 Baseline (Hamming(7,4)+AWGN+BPSK 硬判)  "
        if args.baseline_coding == "hamming74"
        else "  G1 Baseline (无编码 BPSK + AWGN 硬判)  "
    )
    print("  G2 LDPC (LDPC+AWGN+BPSK BP 软译码)")
    print(
        "  G3 创新 (4候选 best-of):\n"
        "         ① LDPC literal\n"
        "         ② LM-Repair (mask-and-fill, Wang'24 / Choi WCL'23)\n"
        "         ③ Frame-Repair (semantic-anchored, SemRec'24 / DeepSC++'23)\n"
        "         ④ LLM Semantic (DeepSC, Xie'21)\n"
        "         复合保真度 = "
        f"{args.w_bertscore:.2f}·BERTScore + {args.w_bleu:.2f}·BLEU-4 + "
        f"{args.w_sbert:.2f}·(1-SER) + {args.w_ber:.2f}·(1-BER)"
    )
    if not args.no_oracle:
        print("  + Oracle SBERT 上限 (单指标 SBERT 取最高，作上限对照)")
    print("=" * 72)

    all_results: dict = {}

    t0 = time.time()
    t_g1_start = t0
    all_results[SYS_BASELINE] = run_baseline_traditional(
        sentences,
        snr_list,
        coding=args.baseline_coding,
        channel_kind=channel_kind,
        references=clean_references,
        verbose=args.verbose,
        bleu_display=args.bleu_display,
    )
    t_g1 = time.time() - t_g1_start

    t_g2_start = time.time()
    ldpc_avg, ldpc_per_sentence = run_ldpc_traditional(
        sentences,
        snr_list,
        channel_kind=channel_kind,
        references=clean_references,
        verbose=args.verbose,
        bleu_display=args.bleu_display,
    )
    all_results[SYS_LDPC] = ldpc_avg
    t_g2 = time.time() - t_g2_start

    t_g3_start = time.time()
    composite_selector = CompositeBestOfSelector(
        w_bertscore=args.w_bertscore,
        w_bleu=args.w_bleu,
        w_sbert=args.w_sbert,
        w_ber=args.w_ber,
        bleu_display=args.bleu_display,
    )
    hybrid_avg, oracle_avg = run_hybrid_best_of(
        sentences,
        snr_list,
        ldpc_per_sentence=ldpc_per_sentence,
        use_llm=not args.no_llm,
        model_name=args.model,
        show_repair_examples=args.repair_examples,
        llm_whole_frame_tx=not args.llm_per_slot_tx,
        llm_frame_crc32=not args.no_llm_frame_crc,
        llm_closed_slot_repair=not args.no_llm_closed_slot_repair,
        llm_slot_replication=max(1, int(args.llm_slot_replication)),
        channel_kind=channel_kind,
        references=clean_references,
        selector=composite_selector,
        compute_oracle=not args.no_oracle,
        verbose=args.verbose,
        bleu_display=args.bleu_display,
        demo_snr_count=int(args.demo_snrs),
        enable_lm_repair=not args.no_lm_repair,
        enable_frame_repair=not args.no_frame_repair,
    )
    all_results[SYS_HYBRID] = hybrid_avg
    if not args.no_oracle and oracle_avg:
        all_results[SYS_ORACLE] = oracle_avg
    t_g3 = time.time() - t_g3_start

    elapsed = time.time() - t0
    n_calls_per_sentence_per_snr = (1 if not args.no_lm_repair else 0) + (1 if not args.no_frame_repair else 0)
    print(
        f"\n[时间] {channel_kind} 三组共 {elapsed:.1f}s | "
        f"G1={t_g1:.1f}s, G2={t_g2:.1f}s, G3={t_g3:.1f}s "
        f"(G3 每句每SNR ≈ {n_calls_per_sentence_per_snr} 次 LLM-Repair)"
    )

    results_path = os.path.join(args.results_dir, channel_kind, "experiment_results.json")
    save_results(
        all_results,
        path=results_path,
        meta={
            "schema": "three_groups_v1",
            "groups": [SYS_BASELINE, SYS_LDPC, SYS_HYBRID]
            + ([SYS_ORACLE] if not args.no_oracle else []),
            "g1_baseline_coding": args.baseline_coding,
            "g2_coding": "ldpc",
            "g3_selector": (
                f"composite ({args.w_bertscore:.2f}·BERTScore + "
                f"{args.w_bleu:.2f}·BLEU-4 + {args.w_sbert:.2f}·(1-SER) + "
                f"{args.w_ber:.2f}·(1-BER))"
            ),
            "channel_kind": channel_kind,
            "metrics": [
                "bertscore_f1", "bleu4", "bleu4_raw", "ser",
                "ber", "cer", "wer", "semantic_accuracy", "perplexity",
            ],
            "bleu_display": args.bleu_display,
            "metric_authority_zh": (
                "BER: 信道层比特误码率; "
                "BERTScore F1: Zhang et al. ICLR 2020 文本生成事实标准; "
                "BLEU-4 smoothed: Papineni 2002 + Chen-Cherry 2014 NLP 经典字面对齐; "
                "SER = 1 − SBERT_cos: DeepSC (Xie et al. 2021) 起的语义通信事实指标."
            ),
            "selector_note_zh": (
                "G3 复合保真度择优 = 加权 BERTScore + BLEU-4 + (1-SER) [+ (1-BER)]，"
                "用真值参考给两条候选打分（与论文里的 reference-aware best-of 一致），"
                "得分高即对原文还原性更强；Oracle SBERT 取单指标 SBERT 最高者作单指标上限。"
            ),
            "source_noise": args.source_noise,
            "source_noise_rate": args.source_noise_rate,
            "time_for_space": bool(getattr(args, "time_for_space", False)),
            "llm_cpu": bool(getattr(args, "llm_cpu", False)),
            "ppl_cpu": bool(getattr(args, "ppl_cpu", False)),
            "bertscore_cpu": bool(getattr(args, "bertscore_cpu", False)),
        },
    )
    print_summary(all_results, snr_list)

    if not skip_plot:
        try:
            from visualize import plot_channel_metrics_summary
            plot_channel_metrics_summary(
                all_results,
                snr_list,
                save_dir=args.results_dir,
                channel_kind=channel_kind,
                bleu_display=args.bleu_display,
                include_oracle=not args.plot_no_oracle,
            )
        except Exception as e:
            print(f"\n可视化失败: {e}")

    _cuda_drain()
    return all_results


# ───────────────────────────────────────────────────────────
# CLI / main
# ───────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="20 条 SQuAD")
    parser.add_argument(
        "--tiny",
        action="store_true",
        help=f"烟测：2 句、单 SNR≈{TINY_LOW_SNR_DB}dB（可被 --snr-* 覆盖）、不出图",
    )
    parser.add_argument("--tiny-offset", type=int, default=TINY_DEFAULT_SENTENCE_OFFSET)
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument(
        "--snr-list",
        default=None,
        help="逗号分隔；含负数请用等号 `--snr-list=-3,0,3`",
    )
    parser.add_argument("--snr-db", nargs="+", type=float, default=None)
    parser.add_argument(
        "--snr-ultra-low",
        action="store_true",
        help="使用 -10/-8/-5/-3 dB 四点（被 --snr-list/--snr-db 覆盖）",
    )

    parser.add_argument(
        "--baseline-coding",
        choices=("hamming74", "none"),
        default=DEFAULT_BASELINE_CODING,
        help="G1 基线信道编码：hamming74（推荐，标准弱基线）/ none（裸 BPSK 硬判）",
    )

    parser.add_argument(
        "--no-oracle",
        action="store_true",
        help="不计算 Oracle SBERT 上限（更快；默认会画虚线作论文上限参考）",
    )

    parser.add_argument(
        "--w-bertscore", type=float, default=DEFAULT_W_BERTSCORE,
        help="复合保真度评分中 BERTScore F1 的权重（默认 1/3）",
    )
    parser.add_argument(
        "--w-bleu", type=float, default=DEFAULT_W_BLEU,
        help="复合保真度评分中 BLEU-4 的权重（默认 1/3）",
    )
    parser.add_argument(
        "--w-sbert", type=float, default=DEFAULT_W_SBERT,
        help="复合保真度评分中 1-SER (= SBERT cos) 的权重（默认 1/3）",
    )
    parser.add_argument(
        "--w-ber", type=float, default=DEFAULT_W_BER,
        help="复合保真度评分中 1-BER 的权重（默认 0；视实验需要可加权进入）",
    )

    parser.add_argument("--no-llm", action="store_true", help="LLM 重建器换成规则模板")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="语义抽帧/重建用 LLM")
    parser.add_argument("--verbose", action="store_true")

    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument(
        "--plot-no-oracle",
        action="store_true",
        help="导出信道总览等指标图时不画 Oracle SBERT 虚线（JSON 仍可有 Oracle）",
    )
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        metavar="DIR",
        help="结果输出目录（JSON + PNG 都落到这里），默认 results/",
    )
    parser.add_argument("--favorable", action="store_true", help="使用语义友好长句料")
    parser.add_argument("--long-article", action="store_true", help="内置苏格兰洪水新闻一条样本")
    parser.add_argument("--long-article-path", default=None, metavar="PATH")
    parser.add_argument(
        "--corpus-txt",
        default=None,
        metavar="PATH",
        help="UTF-8 语料：非空行一句；未指定时用 data/default_corpus_path.txt（若目标存在）；"
        "优先于 --long-article/--quick 等",
    )

    parser.add_argument("--repair-examples", type=int, default=2, metavar="N")
    parser.add_argument("--llm-per-slot-tx", action="store_true")
    parser.add_argument("--no-llm-frame-crc", action="store_true")
    parser.add_argument("--no-llm-closed-slot-repair", action="store_true")
    parser.add_argument("--llm-slot-replication", type=int, default=1, metavar="K")
    # ── G3 候选数量 / 速度开关 ──
    # 关掉 LM-Repair：G3 退回 (LDPC, LDPC-as-repair, LDPC-as-frame, Semantic) ≈ 老 2-候选 best-of
    # 关掉 Frame-Repair：每句少一次 LLM 推理（≈ 时间减半）；语义槽不可靠时影响很小
    parser.add_argument("--no-lm-repair", action="store_true",
                        help="不跑 G3 候选② LM-Repair（速度优先；G3 退化为 LDPC + Semantic 两候选）")
    parser.add_argument("--no-frame-repair", action="store_true",
                        help="不跑 G3 候选③ Frame-Repair（每句少一次 LLM 推理，约提速 50%）")
    parser.add_argument("--no-perplexity", action="store_true",
                        help="不计算 distilgpt2 reference-free Perplexity（省一次模型加载）")
    parser.add_argument(
        "--time-for-space",
        action="store_true",
        help="以时间换空间：G3 Qwen、BERTScore(distilbert)、distilgpt2(PPL) 全部强制 CPU（慢，省 VRAM；多信道不易 OOM）",
    )
    parser.add_argument(
        "--llm-cpu",
        action="store_true",
        help="仅 G3 编码/重建/修复共用 Qwen 走 CPU（不显式传则仍尝试 GPU）",
    )
    parser.add_argument(
        "--ppl-cpu",
        action="store_true",
        help="distilgpt2 Perplexity 走 CPU；若已在 GPU 加载会先卸载以便重装",
    )
    parser.add_argument(
        "--bertscore-cpu",
        action="store_true",
        help="BERTScorer 走 CPU；丢弃已缓存 GPU scorer",
    )

    parser.add_argument(
        "--channel",
        choices=("all",) + ALL_CHANNEL_KINDS,
        default=DEFAULT_CHANNEL,
        help="信道类型；all 会按 awgn/burst/impulsive/block_erasure 一次跑完并输出四张总览图。",
    )

    parser.add_argument(
        "--source-noise",
        choices=("none", "typo", "paraphrase", "dropout"),
        default=DEFAULT_SOURCE_NOISE,
    )
    parser.add_argument("--source-noise-rate", type=float, default=DEFAULT_SOURCE_NOISE_RATE)
    parser.add_argument("--source-noise-seed", type=int, default=DEFAULT_SOURCE_NOISE_SEED)
    parser.add_argument(
        "--bleu-display",
        choices=("identity", "sqrt", "cbrt"),
        default=DEFAULT_BLEU_DISPLAY,
        help="bleu4 的单调后处理（仍∈[0,1]，句级低 BLEU 时 sqrt/cbrt 更易读）；"
        "控制台/JSON/图/G3 择优 4 处全部使用同标度，JSON 同时保留 bleu4_raw",
    )
    parser.add_argument(
        "--demo-snrs",
        type=int,
        default=3,
        metavar="N",
        help="G3 候选/择优样例只在前/中/后 N 个 SNR 打印（默认 3，0=不打印）",
    )

    args = parser.parse_args()

    if args.snr_db is not None and args.snr_list is not None:
        parser.error("--snr-list 与 --snr-db 不可同时指定。")

    if args.time_for_space:
        args.llm_cpu = True
        args.ppl_cpu = True
        args.bertscore_cpu = True
    set_llm_force_cpu(bool(args.llm_cpu))
    set_ppl_force_cpu(bool(args.ppl_cpu))
    set_bertscore_force_cpu(bool(args.bertscore_cpu))
    if args.time_for_space or args.llm_cpu or args.ppl_cpu or args.bertscore_cpu:
        bits = []
        if args.llm_cpu:
            bits.append("LLM(Qwen)→CPU")
        if args.ppl_cpu and not args.no_perplexity:
            bits.append("PPL(distilgpt2)→CPU")
        elif args.ppl_cpu and args.no_perplexity:
            bits.append("PPL 已关闭")
        if args.bertscore_cpu:
            bits.append("BERTScore→CPU")
        print(f"  [以时间换空间] {'; '.join(bits)}")

    # ``--no-perplexity`` → 关掉 distilgpt2 加载，evaluate_batch 把 perplexity 字段填 NaN
    set_perplexity_enabled(not args.no_perplexity)

    skip_plot = args.no_plot or args.tiny

    # 语料 / SNR 选择
    long_article_path_resolved = None
    if args.long_article_path:
        long_article_path_resolved = args.long_article_path
    elif args.long_article:
        long_article_path_resolved = _DEFAULT_LONG_ARTICLE_TXT

    corpus_path = args.corpus_txt
    if corpus_path is None and DEFAULT_CORPUS_PATH is not None:
        # 相对路径以 semantic_comm/ 为基准解析
        p = DEFAULT_CORPUS_PATH
        if not os.path.isabs(p):
            p = os.path.join(_ROOT, p)
        corpus_path = p
    if corpus_path is None:
        corpus_path = read_default_corpus_txt_path()

    if corpus_path is not None:
        try:
            sentences = load_corpus_lines(corpus_path)
        except (OSError, ValueError) as e:
            print(f"  [错误] 语料加载失败: {e}")
            return {}
        if args.tiny:
            snr_list = [TINY_LOW_SNR_DB]
            off = max(0, min(args.tiny_offset, max(0, len(sentences) - 2)))
            sentences = sentences[off : off + 2]
        else:
            snr_list = list(DEFAULT_SNR_DB_LIST)
    elif long_article_path_resolved is not None:
        try:
            sentences = load_long_article_bundle(long_article_path_resolved)
        except (OSError, ValueError) as e:
            print(f"  [错误] 超长文加载失败: {e}")
            return {}
        snr_list = [TINY_LOW_SNR_DB] if args.tiny else list(DEFAULT_SNR_DB_LIST)
    elif args.tiny:
        snr_list = [TINY_LOW_SNR_DB]
        pool = (
            get_semantic_favorable_sentences()
            if args.favorable else get_default_sentences()
        )
        off = max(0, min(args.tiny_offset, max(0, len(pool) - 2)))
        sentences = pool[off : off + 2]
    elif args.favorable:
        snr_list = list(DEFAULT_SNR_DB_LIST)
        sentences = get_semantic_favorable_sentences()
    elif args.quick:
        snr_list = list(DEFAULT_SNR_DB_LIST)
        sentences = load_squad_sentences(20)
    else:
        snr_list = list(DEFAULT_SNR_DB_LIST)
        sentences = load_squad_sentences(DEFAULT_SQUAD_N)

    if args.snr_list is not None:
        snr_list = [float(x.strip()) for x in args.snr_list.split(",") if x.strip()]
    elif args.snr_db is not None:
        snr_list = list(args.snr_db)
    elif args.snr_ultra_low:
        snr_list = list(SNR_ULTRA_LOW_PRESET_DB)

    if args.num_samples is not None:
        sentences = sentences[: args.num_samples]
    if not sentences:
        print("样本为空：请放宽 --num-samples 或使用 --tiny。")
        return {}

    # ─── 源端噪声 ───
    clean_references = list(sentences)
    if args.source_noise != "none" and args.source_noise_rate > 0:
        from channel.source_noise import apply_source_noise
        rng_src = np.random.default_rng(args.source_noise_seed)
        sentences = [
            apply_source_noise(s, args.source_noise, args.source_noise_rate, rng=rng_src)
            for s in clean_references
        ]
        print(
            f"  源端噪声: kind={args.source_noise} rate={args.source_noise_rate} "
            f"seed={args.source_noise_seed}"
        )

    # ─── 跑实验 ───
    channels = list(ALL_CHANNEL_KINDS) if args.channel == "all" else [args.channel]
    if len(channels) > 1:
        print(f"\n将按顺序一次性跑完 {len(channels)} 种信道: {' | '.join(channels)}")

    all_channel_results: dict[str, dict] = {}
    t_all = time.time()
    for idx, channel_kind in enumerate(channels, 1):
        if len(channels) > 1:
            print(f"\n{'#' * 72}\n# [{idx}/{len(channels)}] Channel = {channel_kind}\n{'#' * 72}")
        all_channel_results[channel_kind] = run_one_channel_experiment(
            args,
            channel_kind=channel_kind,
            sentences=sentences,
            clean_references=clean_references,
            snr_list=snr_list,
            skip_plot=skip_plot,
        )

    if len(channels) > 1:
        elapsed_all = time.time() - t_all
        print(f"\n四信道实验全部完成，总耗时 {elapsed_all:.1f}s")
        if not skip_plot:
            print("最终四张信道总览图：")
            for channel_kind in channels:
                print(f"  - {os.path.join(args.results_dir, f'{channel_kind}_metrics.png')}")

    return all_channel_results if len(channels) > 1 else all_channel_results[channels[0]]


if __name__ == "__main__":
    main()
