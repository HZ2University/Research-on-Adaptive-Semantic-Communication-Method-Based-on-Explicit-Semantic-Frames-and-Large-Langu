"""
非高斯 / 突发 / 擦除信道族 —— 用于凸显「语义通信对结构性损伤的鲁棒性」。

所有信道在 ``transmit_bits`` / ``transmit_signal`` 上保持与 :class:`AWGNChannel` 相同的接口；
内部把噪声生成「钩子化」并喂给 LDPC 物理层（``transmit_info_bits_ldpc_with_sampler``）。

公平性：每种非 AWGN 模型在标称 ``snr_db`` 下保持**平均噪声方差**与 AWGN 一致
（``E[σ_t²] = σ_avg² = 1 / (2·snr_linear)``），只是把功率重新分配到突发/脉冲/擦除上。
这样曲线对比的横坐标定义稳定，结论可以归因于「噪声结构」而非「噪声功率」。

参考：
* Gilbert (1960). *Capacity of a burst-noise channel.* BSTJ.
* Elliott (1963). *Estimates of error rates for codes on burst-noise channels.* BSTJ.
* Middleton (1977). *Statistical-physical models of electromagnetic interference.* IEEE T-EMC.
* Vaseghi (2008). *Advanced Digital Signal Processing and Noise Reduction* (Bernoulli‑Gaussian).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


# ──────────────────────────────────────────────────────────────────────────
# 噪声 sampler：返回与给定 shape 同形的噪声向量；σ_avg 由调用者传入
# ──────────────────────────────────────────────────────────────────────────


@dataclass
class GilbertElliottState:
    """两状态马尔可夫信道的运行状态（在多次 sampler 调用之间持有）。"""

    in_bad: bool = False


def make_awgn_sampler(rng: np.random.Generator) -> Callable[[tuple, float], np.ndarray]:
    def _sample(shape: tuple, sigma_avg: float) -> np.ndarray:
        return rng.normal(0.0, sigma_avg, size=shape)

    return _sample


def make_burst_sampler(
    rng: np.random.Generator,
    *,
    p_gb: float = 0.005,
    p_bg: float = 0.20,
    alpha_good: float = 0.5,
    state: Optional[GilbertElliottState] = None,
) -> Callable[[tuple, float], np.ndarray]:
    """
    Gilbert‑Elliott 两状态突发：

      * GOOD 态 σ²_G = α_g · σ²_avg
      * BAD 态  σ²_B = α_b · σ²_avg，由稳态平均功率约束自动求解
        (π_G·α_g + π_B·α_b = 1，π_B = p_gb / (p_gb + p_bg))

    典型参数（默认）：``π_B ≈ 2.4 %``，BAD 态方差是 GOOD 态的 ~21×（≈ 13 dB），
    平均突发长度 ``1/p_bg = 5`` 比特；与 IEEE 802.11/802.15.4 在干扰 / 多径深衰下
    经验拟合区间一致。
    """
    p_gb = float(np.clip(p_gb, 1e-6, 0.5))
    p_bg = float(np.clip(p_bg, 1e-6, 0.99))
    pi_b = p_gb / (p_gb + p_bg)
    pi_g = 1.0 - pi_b
    alpha_b = max(1.0, (1.0 - pi_g * alpha_good) / max(pi_b, 1e-9))
    st = state or GilbertElliottState(in_bad=False)

    def _sample(shape: tuple, sigma_avg: float) -> np.ndarray:
        n = int(np.prod(shape)) if shape else 0
        if n == 0:
            return np.zeros(shape, dtype=float)
        # 逐符号驱动状态机：保持时间相关性（突发长度 ~ Geom(p_bg)）
        out = np.empty(n, dtype=float)
        s_g = sigma_avg * np.sqrt(alpha_good)
        s_b = sigma_avg * np.sqrt(alpha_b)
        # 一次性抽 Bernoulli 状态转移 + 高斯随机数提升性能
        u = rng.random(n)
        gauss = rng.standard_normal(n)
        for i in range(n):
            if st.in_bad:
                if u[i] < p_bg:
                    st.in_bad = False
            else:
                if u[i] < p_gb:
                    st.in_bad = True
            out[i] = (s_b if st.in_bad else s_g) * gauss[i]
        return out.reshape(shape)

    return _sample


def make_impulsive_sampler(
    rng: np.random.Generator,
    *,
    p_imp: float = 0.05,
    alpha_bg: float = 0.5,
) -> Callable[[tuple, float], np.ndarray]:
    """
    Bernoulli‑Gaussian / Middleton Class A 退化：

      * 1−p_imp 概率使用 σ²_bg = α_bg · σ²_avg
      * p_imp 概率使用 σ²_imp = α_imp · σ²_avg，α_imp 由 ``E[σ²]=σ²_avg`` 解出。

    默认 ``p_imp=5 %``、``α_bg=0.5`` → ``α_imp ≈ 10.5``（脉冲峰值噪声方差是平均的 ~21×，
    单符号瞬时 SNR 比标称值低 ~13 dB）。在该模型下 LDPC 的 BP 译码用「均匀高斯」LLR
    `Lc = 2y/σ²_avg` 作为软信息，与真实重尾分布严重失配，所以失锁概率显著高于 AWGN。
    """
    p_imp = float(np.clip(p_imp, 1e-6, 0.5))
    alpha_bg = float(np.clip(alpha_bg, 1e-3, 1.0))
    alpha_imp = max(1.0, (1.0 - (1.0 - p_imp) * alpha_bg) / max(p_imp, 1e-9))

    def _sample(shape: tuple, sigma_avg: float) -> np.ndarray:
        n = int(np.prod(shape)) if shape else 0
        if n == 0:
            return np.zeros(shape, dtype=float)
        gauss = rng.standard_normal(n)
        is_imp = rng.random(n) < p_imp
        sigma = np.where(is_imp, sigma_avg * np.sqrt(alpha_imp), sigma_avg * np.sqrt(alpha_bg))
        return (sigma * gauss).reshape(shape)

    return _sample


def make_block_erasure_sampler(
    rng: np.random.Generator,
    *,
    p_blk: float = 0.05,
    block_size: int = 64,
    alpha_good: float = 0.5,
) -> Callable[[tuple, float], np.ndarray]:
    """
    块状深衰落：每 ``block_size`` 比特为一帧，按概率 ``p_blk`` 整段被擦除
    （等效巨大噪声方差，BP 软信息接近 0），其余段使用 σ²_good = α_good · σ²_avg。

    保持平均功率：α_erase = (1 − (1−p_blk)·α_good) / p_blk。
    `block_size=64` 与 LDPC `n_code=128` 处于同一量级 → 一次擦除可吞掉一个码字
    的过半比特，BP 不可恢复（LDPC 经典「列重 d_v=3 → 突发上界 ~ d_v/2」失效）。
    """
    p_blk = float(np.clip(p_blk, 1e-6, 0.5))
    alpha_good = float(np.clip(alpha_good, 1e-3, 1.0))
    alpha_erase = max(1.0, (1.0 - (1.0 - p_blk) * alpha_good) / max(p_blk, 1e-9))

    def _sample(shape: tuple, sigma_avg: float) -> np.ndarray:
        n = int(np.prod(shape)) if shape else 0
        if n == 0:
            return np.zeros(shape, dtype=float)
        gauss = rng.standard_normal(n)
        nb = (n + block_size - 1) // block_size
        erase = rng.random(nb) < p_blk
        sigma = np.empty(n, dtype=float)
        for b in range(nb):
            s = sigma_avg * (np.sqrt(alpha_erase) if erase[b] else np.sqrt(alpha_good))
            sigma[b * block_size : (b + 1) * block_size] = s
        return (sigma * gauss).reshape(shape)

    return _sample
