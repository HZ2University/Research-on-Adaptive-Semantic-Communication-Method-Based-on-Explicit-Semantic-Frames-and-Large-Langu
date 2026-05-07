"""
Hamming(7,4) 编/译码 — 与 LDPC 对位的「普通信道编码」基线。

- 每 4 个信息比特 → 7 个码字比特（rate 4/7 ≈ 0.571，与 LDPC 的码率档位对齐到同一数量级）。
- 译码采用经典硬判决 + 校正子（syndrome）查表，单比特纠错。
- 与 LDPC 的 BP 软译码相比：硬判 + 短码长 + 仅纠 1 比特错，因此在中低 SNR 时
  明显劣于 LDPC，是论文里展示「LDPC 强、未编码弱」的标准配对（教科书级）。

接口约定：与 ``LDPCBPSKAWGN`` 一致——给定信息比特数组，返回译码后的信息比特数组，
所以可以无侵入地放进 ``AWGNChannel.transmit_bits``。

参考：Hamming(1950)；MacKay (2003) "Information Theory, Inference, and Learning Algorithms" §1.2。
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np


_G_74 = np.array(
    [
        [1, 0, 0, 0, 1, 1, 0],
        [0, 1, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ],
    dtype=np.int8,
)


_H_74 = np.array(
    [
        [1, 1, 0, 1, 1, 0, 0],
        [1, 0, 1, 1, 0, 1, 0],
        [0, 1, 1, 1, 0, 0, 1],
    ],
    dtype=np.int8,
)


_SYNDROME_TO_BIT: dict[int, int] = {}
for _bit in range(7):
    err = np.zeros(7, dtype=np.int8)
    err[_bit] = 1
    syn = (_H_74 @ err) % 2
    key = int(syn[0]) * 4 + int(syn[1]) * 2 + int(syn[2])
    _SYNDROME_TO_BIT[key] = _bit


def encode_hamming74(info_bits: np.ndarray) -> tuple[np.ndarray, int]:
    """4 信息比特 → 7 码字比特；尾不足 4 比特时用 0 填充。

    Returns:
        (codeword_bits, pad_len): ``codeword_bits`` 长度恒为 7×ceil(K/4)；``pad_len`` 用于
        译码侧反向裁剪信息比特尾巴。
    """
    info_bits = np.asarray(info_bits, dtype=np.int8).ravel() & 1
    pad = (-len(info_bits)) % 4
    if pad:
        info_bits = np.concatenate([info_bits, np.zeros(pad, dtype=np.int8)])
    blocks = info_bits.reshape(-1, 4)
    codewords = (blocks @ _G_74) % 2
    return codewords.reshape(-1).astype(np.int8), int(pad)


def decode_hamming74(received_bits: np.ndarray, pad: int = 0) -> np.ndarray:
    """硬判决 + 校正子查表，单比特纠错。多比特错时返回未纠正的 4 信息位（标准弱译码行为）。"""
    rec = np.asarray(received_bits, dtype=np.int8).ravel() & 1
    n_blocks = len(rec) // 7
    if n_blocks == 0:
        return np.zeros(0, dtype=np.int8)
    blocks = rec[: n_blocks * 7].reshape(n_blocks, 7).copy()

    syndrome = (blocks @ _H_74.T) % 2
    keys = (
        syndrome[:, 0].astype(int) * 4
        + syndrome[:, 1].astype(int) * 2
        + syndrome[:, 2].astype(int)
    )
    for i, k in enumerate(keys):
        if k == 0:
            continue
        bit = _SYNDROME_TO_BIT.get(int(k))
        if bit is not None:
            blocks[i, bit] ^= 1

    info = blocks[:, :4].reshape(-1)
    if pad:
        info = info[: len(info) - pad]
    return info.astype(np.int8)


def transmit_info_bits_hamming74(
    info_bits: np.ndarray,
    snr_linear: float,
    *,
    noise_sampler: Optional[Callable[[tuple, float], np.ndarray]] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """信息比特 → Hamming(7,4) 编码 → BPSK → AWGN/采样器 → 硬判 → 译码 → 信息比特。

    与 ``transmit_info_bits_ldpc`` 一致的「平均功率以 ``snr_linear`` 标定（BPSK 符号功率为 1）」。
    """
    info_bits = np.asarray(info_bits, dtype=np.int8).ravel() & 1
    if len(info_bits) == 0:
        return info_bits.copy()

    coded, pad = encode_hamming74(info_bits)
    symbols = 2.0 * coded.astype(np.float64) - 1.0
    noise_std = float(np.sqrt(1.0 / (2.0 * snr_linear)))

    if noise_sampler is not None:
        noise = noise_sampler(symbols.shape, noise_std)
    else:
        if rng is None:
            rng = np.random.default_rng()
        noise = rng.standard_normal(symbols.shape) * noise_std

    received = symbols + noise
    hard = (received > 0).astype(np.int8)
    return decode_hamming74(hard, pad=pad)
