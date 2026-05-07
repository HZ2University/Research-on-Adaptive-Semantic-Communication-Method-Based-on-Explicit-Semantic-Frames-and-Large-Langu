"""
LDPC (systematic Gallagher) over BPSK + AWGN with log-domain BP decoding.

Uses ``pyldpc`` which maps coded bits as ``(-1)^c`` antipodal symbols; our link
uses ``2c-1`` (bit 1 → +1), so decoded observations must be negated before
``decode`` (see README / PyLDPC examples).
"""

from __future__ import annotations

import warnings
from typing import Tuple

import numpy as np

from pyldpc import decode, get_message, make_ldpc
from pyldpc import utils as pyld_utils

# Small regular code: keeps per-block BP cost low for experiment scripts.
_LDPC_PARAMS = dict(n_code=128, d_v=3, d_c=8, systematic=True, seed=42)

_LDPC_TUPLE: Tuple[np.ndarray, np.ndarray, int, int] | None = None


def _metrics() -> Tuple[np.ndarray, np.ndarray, int, int]:
    global _LDPC_TUPLE
    if _LDPC_TUPLE is not None:
        return _LDPC_TUPLE

    H, G = make_ldpc(sparse=False, **_LDPC_PARAMS)
    if hasattr(G, "toarray"):
        G = G.toarray()
    if hasattr(H, "toarray"):
        H = H.toarray()
    n, k = G.shape
    _LDPC_TUPLE = (H.astype(np.int64), G.astype(np.int64), int(n), int(k))
    return _LDPC_TUPLE


def ldpc_block_shape() -> Tuple[int, int]:
    """Return (n_code, k_info) for the cached LDPC configuration."""
    _, _, n, k = _metrics()
    return n, k


def encode_codeword(G: np.ndarray, info_bits: np.ndarray) -> np.ndarray:
    """GF(2) encode: ``c = G @ u`` with ``c`` length ``n``."""
    u = info_bits.astype(np.int64).reshape(-1, 1)
    return pyld_utils.binaryproduct(G, u).astype(np.int64).ravel()


def transmit_info_bits_ldpc(
    info_bits: np.ndarray,
    snr_linear: float,
    *,
    maxiter: int = 2000,
    noise_sampler: "callable | None" = None,
) -> np.ndarray:
    """
    Segment ``info_bits`` into k-bit blocks (zero-pad), LDPC-encode, BPSK+noise,
    BP-decode, strip padding. Returns same length as ``info_bits``.

    ``snr_linear`` matches ``AWGNChannel.snr_linear`` (avg noise variance ``1/(2*snr_linear)``).

    ``noise_sampler``: 可选的噪声生成回调 ``(shape, sigma_avg) -> ndarray``。
    传入则替换默认 ``np.random.normal``，用于 burst / impulsive / block-erasure 等
    非 i.i.d. AWGN 模型的对照实验。BP 译码仍按 AWGN 的 LLR ``Lc=2y/σ²_avg`` 译，
    所以**模型失配是有意为之**——这正是凸显语义通信结构性鲁棒性的设计点。
    """
    if info_bits.size == 0:
        return info_bits.astype(int).copy()

    H, G, n, k = _metrics()
    bits = info_bits.astype(np.int64).ravel()
    pad = int((k - (bits.size % k)) % k)
    if pad:
        padded = np.concatenate([bits, np.zeros(pad, dtype=np.int64)])
    else:
        padded = bits

    noise_std = float(np.sqrt(1.0 / (2.0 * snr_linear)))
    var = noise_std ** 2
    # pyldpc uses var = 10**(-SNR_py/10) with L_c = 2*y/var
    snr_py_db = float(10.0 * np.log10(1.0 / var))

    out_parts: list[np.ndarray] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for start in range(0, padded.size, k):
            u = padded[start : start + k]
            c = encode_codeword(G, u)
            symbols = 2 * c.astype(float) - 1.0
            if noise_sampler is None:
                noise = np.random.normal(0.0, noise_std, symbols.shape)
            else:
                noise = noise_sampler(symbols.shape, noise_std)
            y = symbols + noise
            x_hat = decode(H, -y, snr_py_db, maxiter=maxiter)
            u_hat = get_message(G, np.asarray(x_hat).astype(int).ravel())
            out_parts.append(np.asarray(u_hat).astype(np.int64).ravel())

    decoded = np.concatenate(out_parts).ravel()
    return decoded[: bits.size]


def bpsk_channel_llrs(
    received: np.ndarray, noise_variance: float
) -> np.ndarray:
    """LLRs matching pyldpc: ``Lc = 2*y/var`` under ``(-1)^c`` modulation."""
    received = np.asarray(received, dtype=float)
    v = float(noise_variance)
    return (2.0 * received / v)
