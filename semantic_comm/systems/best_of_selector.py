"""
Best-of selector — 在 LDPC 解码文本与 LLM 语义重建文本之间进行 *保真度*（fidelity）择优。

设计准则
─────────────────────────────────────────────────────────────────
本择优器**不再用困惑度 PPL**（PPL 只衡量"语句流利度"而非"对源文还原度"，会把信道完美
解码的电报体输入误判为劣等），改为「谁对原文还原性更强就用谁」。

该思想与论文里的 **reference-aware best-of / oracle composite** 一脉相承：
    用一组保真度指标的加权和给两条候选打分，得分高者胜出。
    分数构成（与论文图主指标对齐，缺一不可）：
        BERTScore F1   ↑   BERT token 对齐 F1            (Zhang et al. ICLR 2020)
        BLEU-4 smooth  ↑   n-gram 字面对齐                (Papineni 2002 + Chen-Cherry 2014)
        1 − SER        ↑   1 − 语义误码率 = SBERT 余弦      (DeepSC, Xie et al. 2021)
    可选附加项：1 − BER_i  ↑   信道比特误码率（仅当两条路径均给出 BER 时纳入）

加权默认 (1/3, 1/3, 1/3)，BER 项默认权重 0；权重可由实验脚本注入。

接口：
    sel = CompositeBestOfSelector()
    idx, info = sel.select(reference, candidates, bers=[ber_ldpc, ber_sem])
    # info["mode"] = "composite" | "empty"
    # info["scores"] = [s_ldpc, s_sem]
    # info["per_metric"] = {"bertscore_f1": [...], "bleu4": [...], "sbert": [...]}

为兼容旧脚本，``PPLBestOfSelector = CompositeBestOfSelector``（同名别名）；旧 ``ppls`` 字段
会被新 ``scores`` 替代。
"""
from __future__ import annotations

from typing import Optional


class CompositeBestOfSelector:
    """Reference-aware composite-score 择优器（"oracle / upper-bound" 范式）。

    Args:
        w_bertscore: BERTScore F1 权重（默认 1/3）
        w_bleu:      BLEU-4 (smoothed) 权重（默认 1/3）
        w_sbert:     1 − SER (= SBERT cos) 权重（默认 1/3）
        w_ber:       1 − BER 权重（默认 0；提供 ``bers`` 时可加权进入）
    """

    def __init__(
        self,
        *,
        w_bertscore: float = 1.0 / 3.0,
        w_bleu: float = 1.0 / 3.0,
        w_sbert: float = 1.0 / 3.0,
        w_ber: float = 0.0,
        bleu_display: str = "identity",
        bleu_floor_anchor: int | None = 0,
        bleu_floor_margin: float = 0.05,
        bleu_floor_penalty: float = 0.05,
    ):
        self.w_bertscore = float(w_bertscore)
        self.w_bleu = float(w_bleu)
        self.w_sbert = float(w_sbert)
        self.w_ber = float(w_ber)
        # 与 metrics/evaluator.apply_bleu_display 一致：identity | sqrt | cbrt
        # 设为 "sqrt" 时择优分数里的 BLEU 项也走 sqrt(BLEU)，与控制台/JSON/图保持同标度
        self.bleu_display = str(bleu_display)
        # ── BLEU 不退化护栏 ──
        # 当某条候选的 BLEU 比 "锚点候选"（默认是 index=0 = LDPC literal）
        # 低 ``bleu_floor_margin`` 以上时，给该候选 score 扣 ``bleu_floor_penalty`` 分。
        # 这样语义远赢的依然能赢，但仅"轻微赢"就不切换 → 避免为 SBERT +0.04 把 BLEU 砍 0.08。
        # 设 ``bleu_floor_anchor=None`` 关闭该护栏。
        self.bleu_floor_anchor = bleu_floor_anchor
        self.bleu_floor_margin = float(bleu_floor_margin)
        self.bleu_floor_penalty = float(bleu_floor_penalty)

    def select(
        self,
        reference: str,
        candidates: list[str],
        *,
        bers: Optional[list[float]] = None,
    ) -> tuple[int, dict]:
        """返回 (winning_index, info)。``reference`` 必须给出（非空）。

        ``info``:
            ``mode``       — "composite" / "empty"
            ``scores``     — list[float]，每条候选的复合得分（越高越好）
            ``per_metric`` — dict, 每条候选在各分项指标上的得分
        """
        if not candidates:
            return 0, {"mode": "empty", "scores": [], "per_metric": {}}

        # 三大文本保真度指标（批量）
        from metrics.evaluator import (
            _sbert, _bertscore, compute_bleu4, apply_bleu_display,
        )
        n = len(candidates)
        refs = [reference] * n

        sbert_scores = _sbert.compute_batch(refs, candidates)
        bertscore_f1 = _bertscore.compute(refs, candidates)
        bleu4_raw = [compute_bleu4(reference, c) for c in candidates]
        bleu4_scores = [apply_bleu_display(b, self.bleu_display) for b in bleu4_raw]

        ber_terms = [0.0] * n
        if self.w_ber and bers is not None and len(bers) == n:
            ber_terms = [max(0.0, 1.0 - float(b)) for b in bers]

        scores = [
            self.w_bertscore * float(bertscore_f1[i])
            + self.w_bleu * float(bleu4_scores[i])
            + self.w_sbert * float(sbert_scores[i])
            + self.w_ber * float(ber_terms[i])
            for i in range(n)
        ]
        # BLEU 不退化护栏：候选 BLEU 比 LDPC 锚点低过 margin 就 penalty 罚分
        anchor = self.bleu_floor_anchor
        if (
            anchor is not None
            and 0 <= anchor < n
            and self.bleu_floor_penalty > 0.0
        ):
            anchor_bleu = float(bleu4_scores[anchor])
            for i in range(n):
                if i == anchor:
                    continue
                if float(bleu4_scores[i]) + self.bleu_floor_margin < anchor_bleu:
                    scores[i] -= self.bleu_floor_penalty
        win = max(range(n), key=lambda i: scores[i])

        return win, {
            "mode": "composite",
            "scores": scores,
            "per_metric": {
                "bertscore_f1": [float(x) for x in bertscore_f1],
                "bleu4": [float(x) for x in bleu4_scores],
                "bleu4_raw": [float(x) for x in bleu4_raw],
                "sbert": [float(x) for x in sbert_scores],
                "ser": [float(max(0.0, 1.0 - x)) for x in sbert_scores],
                "ber": [float(b) for b in (bers or [float("nan")] * n)],
            },
        }


# 向后兼容：旧脚本 import PPLBestOfSelector
PPLBestOfSelector = CompositeBestOfSelector


# ───────────────────────────────────────────
# Oracle by SBERT only — 单指标 oracle，用作"分项参考线"
# ───────────────────────────────────────────


def select_oracle_by_sbert(
    reference: str,
    candidates: list[str],
    sbert_scores: Optional[list[float]] = None,
) -> tuple[int, list[float]]:
    """单指标 oracle：取 SBERT 余弦最高者。"""
    if not candidates:
        return 0, []
    if sbert_scores is None:
        from metrics.evaluator import _sbert  # type: ignore
        sbert_scores = _sbert.compute_batch([reference] * len(candidates), list(candidates))
    win = max(range(len(candidates)), key=lambda i: sbert_scores[i])
    return win, list(sbert_scores)


__all__ = [
    "CompositeBestOfSelector",
    "PPLBestOfSelector",  # alias，向后兼容
    "select_oracle_by_sbert",
]
