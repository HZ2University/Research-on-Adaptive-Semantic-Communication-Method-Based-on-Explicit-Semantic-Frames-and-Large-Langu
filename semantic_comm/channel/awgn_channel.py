"""
AWGN信道模型 — 加性高斯白噪声信道
支持连续信号（深度学习语义通信）和离散比特（传统数字通信）两种模式
亦支持非 AWGN 实验信道（``channel_kind`` ∈ {awgn, burst, impulsive, block_erasure}），
平均噪声功率与 AWGN 等价但分布结构不同——用于凸显语义通信对结构性损伤的鲁棒性。
"""
from typing import Callable, Optional

import numpy as np

from .hamming import transmit_info_bits_hamming74
from .ldpc_bpsk import transmit_info_bits_ldpc
from .nonawgn import (
    GilbertElliottState,
    make_awgn_sampler,
    make_block_erasure_sampler,
    make_burst_sampler,
    make_impulsive_sampler,
)


_VALID_CODING = ("ldpc", "hamming74", "none")


_NoiseSampler = Callable[[tuple, float], np.ndarray]


class AWGNChannel:
    """加性高斯白噪声 / 突发 / 脉冲 / 块擦除信道，对外接口与原 AWGN 一致。"""

    _SUPPORTED_KINDS = ("awgn", "burst", "impulsive", "block_erasure")

    def __init__(
        self,
        snr_db: float,
        *,
        use_ldpc: bool = True,
        coding: Optional[str] = None,
        ldpc_maxiter: int = 2000,
        channel_kind: str = "awgn",
        burst_p_gb: float = 0.005,
        burst_p_bg: float = 0.20,
        burst_alpha_good: float = 0.5,
        impulsive_p: float = 0.05,
        impulsive_alpha_bg: float = 0.5,
        erasure_p: float = 0.05,
        erasure_block: int = 64,
        rng_seed: Optional[int] = None,
    ):
        """
        Args:
            snr_db: 信道 SNR（dB）；噪声方差 ``σ²_avg = 1 / (2 * 10^{SNR/10})``
                （BPSK 符号功率归一为 1）。非 AWGN 模型保持「平均功率不变」的标定。
            use_ldpc: 兼容旧版接口；``coding=None`` 时由本字段决定（True→ldpc，False→none）。
            coding: 显式选择信道编码 — ``ldpc`` / ``hamming74`` / ``none``。
                * ``ldpc``: BPSK + AWGN + BP 软译码（强基线，论文主对比）。
                * ``hamming74``: 4/7 码率硬判 Hamming，单比特纠错（弱基线，对应"普通信道编码"）。
                * ``none``: 无编码 BPSK + 硬判（原 ``use_ldpc=False`` 行为）。
            channel_kind: ``awgn`` (默认) / ``burst`` (Gilbert‑Elliott) /
                ``impulsive`` (Bernoulli‑Gaussian / Middleton Class A) /
                ``block_erasure`` (块状深衰落)。
        """
        self.snr_db = snr_db
        self.snr_linear = 10 ** (snr_db / 10)
        if coding is None:
            coding = "ldpc" if use_ldpc else "none"
        if coding not in _VALID_CODING:
            raise ValueError(
                f"unknown coding={coding!r}, expected one of {_VALID_CODING}"
            )
        self.coding = coding
        self.use_ldpc = (coding == "ldpc")
        self.ldpc_maxiter = int(ldpc_maxiter)
        if channel_kind not in self._SUPPORTED_KINDS:
            raise ValueError(
                f"unknown channel_kind={channel_kind!r}, expected one of {self._SUPPORTED_KINDS}"
            )
        self.channel_kind = channel_kind
        self._rng = np.random.default_rng(rng_seed)
        self._burst_state = GilbertElliottState()
        self._burst_p_gb = burst_p_gb
        self._burst_p_bg = burst_p_bg
        self._burst_alpha_good = burst_alpha_good
        self._impulsive_p = impulsive_p
        self._impulsive_alpha_bg = impulsive_alpha_bg
        self._erasure_p = erasure_p
        self._erasure_block = erasure_block
        self._sampler: _NoiseSampler = self._build_sampler(channel_kind)

    def _build_sampler(self, kind: str) -> _NoiseSampler:
        if kind == "awgn":
            return make_awgn_sampler(self._rng)
        if kind == "burst":
            return make_burst_sampler(
                self._rng,
                p_gb=self._burst_p_gb,
                p_bg=self._burst_p_bg,
                alpha_good=self._burst_alpha_good,
                state=self._burst_state,
            )
        if kind == "impulsive":
            return make_impulsive_sampler(
                self._rng,
                p_imp=self._impulsive_p,
                alpha_bg=self._impulsive_alpha_bg,
            )
        if kind == "block_erasure":
            return make_block_erasure_sampler(
                self._rng,
                p_blk=self._erasure_p,
                block_size=self._erasure_block,
                alpha_good=self._burst_alpha_good,
            )
        raise ValueError(kind)

    def transmit_bits(self, bits: np.ndarray) -> np.ndarray:
        """比特域传输；噪声形态由 ``channel_kind`` 决定，平均功率以 ``snr_db`` 标定。"""
        bits = np.asarray(bits, dtype=int).ravel()
        sampler = None if self.channel_kind == "awgn" else self._sampler
        if self.coding == "ldpc":
            return transmit_info_bits_ldpc(
                bits,
                self.snr_linear,
                maxiter=self.ldpc_maxiter,
                noise_sampler=sampler,
            ).astype(int)
        if self.coding == "hamming74":
            return transmit_info_bits_hamming74(
                bits,
                self.snr_linear,
                noise_sampler=sampler,
                rng=self._rng,
            ).astype(int)
        return self._transmit_bits_uncoded(bits)

    def _transmit_bits_uncoded(self, bits: np.ndarray) -> np.ndarray:
        """无编码 BPSK + 噪声 + 硬判决；噪声形态由 ``channel_kind`` 决定。"""
        symbols = 2.0 * bits.astype(float) - 1.0
        noise_std = float(np.sqrt(1.0 / (2.0 * self.snr_linear)))
        noise = self._sampler(symbols.shape, noise_std)
        received = symbols + noise
        return (received > 0).astype(int)

    # 保留旧名供测试用
    def _transmit_bits_hard_uncoded(self, bits: np.ndarray) -> np.ndarray:
        return self._transmit_bits_uncoded(bits)

    def transmit_signal(self, signal: "torch.Tensor") -> "torch.Tensor":
        """
        深度学习语义通信：对归一化连续信号添加AWGN噪声
        signal: 归一化后的复数或实数张量，形状 (batch, channel_dim)
        返回：含噪信号张量
        """
        import torch

        # 功率归一化
        power = torch.mean(signal ** 2)
        signal_normalized = signal / (torch.sqrt(power) + 1e-8)

        # 噪声方差 = 1 / SNR_linear（信号功率归一为1）
        noise_std = np.sqrt(1.0 / self.snr_linear)
        noise = torch.randn_like(signal_normalized) * noise_std

        return signal_normalized + noise

    def get_ber_theory(self) -> float:
        """BPSK理论误码率 BER = Q(sqrt(2*SNR))"""
        from scipy.special import erfc
        return 0.5 * erfc(np.sqrt(self.snr_linear))


def comparison_awgn_channel(
    snr_db: float,
    *,
    use_ldpc: bool = True,
    coding: Optional[str] = None,
    ldpc_maxiter: int = 2000,
    channel_kind: str = "awgn",
    rng_seed: Optional[int] = None,
    burst_p_gb: float = 0.005,
    burst_p_bg: float = 0.20,
    impulsive_p: float = 0.05,
    erasure_p: float = 0.05,
    erasure_block: int = 64,
) -> AWGNChannel:
    """
    论文对比实验所用的共享信道工厂。三档信道编码：
      * ``coding="ldpc"`` — BPSK + AWGN + BP 软译码（强基线，主对比）
      * ``coding="hamming74"`` — Hamming(7,4) 硬判（普通信道编码，弱基线）
      * ``coding="none"`` — 无编码 BPSK + 硬判（最弱基线 / 旧版 ``use_ldpc=False``）
    ``coding=None``（默认）时回退到 ``use_ldpc`` 字段的旧行为，便于已有调用点不动。

    ``channel_kind`` 选 ``burst`` / ``impulsive`` / ``block_erasure`` 时，LDPC 的 BP 软信息
    仍按 AWGN 假设构造，模型失配是有意为之，用以凸显语义通信结构性鲁棒性的边界。
    """
    return AWGNChannel(
        snr_db,
        use_ldpc=use_ldpc,
        coding=coding,
        ldpc_maxiter=ldpc_maxiter,
        channel_kind=channel_kind,
        rng_seed=rng_seed,
        burst_p_gb=burst_p_gb,
        burst_p_bg=burst_p_bg,
        impulsive_p=impulsive_p,
        erasure_p=erasure_p,
        erasure_block=erasure_block,
    )
