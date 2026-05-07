"""
传统数字通信系统
流程：文本 → UTF-8编码 → Huffman压缩（可选）→ 比特流经 LDPC+BPSK+AWGN（AWGNChannel 默认）
或 裸 BPSK+硬判（构造 ``AWGNChannel(..., use_ldpc=False)``）→ 解码 → 文本
"""
import numpy as np
from collections import Counter
import heapq


class HuffmanNode:
    def __init__(self, char, freq):
        self.char = char
        self.freq = freq
        self.left: "HuffmanNode | None" = None
        self.right: "HuffmanNode | None" = None

    def __lt__(self, other):
        return self.freq < other.freq


class HuffmanCodec:
    """Huffman编解码器"""

    def __init__(self, text_corpus: str):
        freq = Counter(text_corpus)
        heap = [HuffmanNode(ch, f) for ch, f in freq.items()]
        heapq.heapify(heap)

        while len(heap) > 1:
            lo = heapq.heappop(heap)
            hi = heapq.heappop(heap)
            merged = HuffmanNode(None, lo.freq + hi.freq)
            merged.left = lo
            merged.right = hi
            heapq.heappush(heap, merged)

        self.codes: dict[str, str] = {}
        self.reverse_codes: dict[str, str] = {}
        if heap:
            self._build_codes(heap[0], "")

    def _build_codes(self, node, prefix):
        if node is None:
            return
        if node.char is not None:
            self.codes[node.char] = prefix if prefix else "0"
            self.reverse_codes[prefix if prefix else "0"] = node.char
        else:
            self._build_codes(node.left, prefix + "0")
            self._build_codes(node.right, prefix + "1")

    def encode(self, text: str) -> np.ndarray:
        bits_str = ""
        for ch in text:
            if ch in self.codes:
                bits_str += self.codes[ch]
            else:
                # 未知字符回退到8bit ASCII
                bits_str += format(ord(ch) & 0xFF, "08b")
        return np.array([int(b) for b in bits_str], dtype=int)

    def decode(self, bits: np.ndarray) -> str:
        bits_str = "".join(str(b) for b in bits)
        result = []
        buf = ""
        for b in bits_str:
            buf += b
            if buf in self.reverse_codes:
                result.append(self.reverse_codes[buf])
                buf = ""
        return "".join(result)


class TraditionalDigitalSystem:
    """
    传统数字通信：比特级链路，无结构化语义。

    **与 LLM 语义 Modem 对比时的物理层对齐：** ``transmit(..., channel)`` 建议使用
    ``comparison_awgn_channel(snr_db)``（默认 LDPC+BPSK+AWGN+BP 软译码），两套系统共用同一
    ``transmit_bits`` 行为；传入 ``AWGNChannel(..., use_ldpc=False)`` 则为无冗余硬判基线。
    信源侧为逐字符 8 bit 展开（或可选 Huffman），以保证实验可复现。
    """

    def __init__(self, use_huffman: bool = False, corpus: str = ""):
        self.use_huffman = use_huffman
        self.codec = HuffmanCodec(corpus) if use_huffman and corpus else None

    def text_to_bits(self, text: str) -> np.ndarray:
        if self.use_huffman and self.codec:
            return self.codec.encode(text)
        # UTF-8每个字符8bit
        bits = []
        for ch in text:
            byte_val = ord(ch) & 0xFF
            bits.extend([int(b) for b in format(byte_val, "08b")])
        return np.array(bits, dtype=int)

    def bits_to_text(self, bits: np.ndarray) -> str:
        if self.use_huffman and self.codec:
            return self.codec.decode(bits)
        # 每8bit还原一个字符
        chars = []
        for i in range(0, len(bits) - 7, 8):
            byte_bits = bits[i : i + 8]
            byte_val = int("".join(str(b) for b in byte_bits), 2)
            chars.append(chr(byte_val))
        return "".join(chars)

    def transmit(self, text: str, channel) -> tuple[str, float]:
        """
        ``channel.transmit_bits``：与 LLM 语义对比时请用 ``comparison_awgn_channel``，
        保证传统组与语义组物理层（LDPC+BPSK 等）一致。
        返回 (接收文本, BER)（BER 为信息比特层）。
        """
        original_bits = self.text_to_bits(text)
        received_bits = channel.transmit_bits(original_bits)

        # 统计实际BER
        errors = np.sum(original_bits != received_bits)
        ber = errors / len(original_bits) if len(original_bits) > 0 else 0.0

        received_text = self.bits_to_text(received_bits)
        return received_text, ber

    def get_compression_ratio(self, text: str) -> float:
        """压缩比：Huffman比特数 / UTF-8比特数"""
        if not (self.use_huffman and self.codec):
            return 1.0
        huffman_bits = len(self.codec.encode(text))
        utf8_bits = len(text) * 8
        return huffman_bits / utf8_bits
