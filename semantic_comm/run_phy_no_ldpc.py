"""
向后兼容入口：等价于 ``experiment.main`` 但把 G1 基线信道编码切换为 ``none``
（裸 BPSK + 硬判，最弱基线）。论文 / 报告里通常仍推荐使用 ``hamming74``
（默认）作为对照，本入口主要用于「彻底无信道编码」对照实验。

用法（在 semantic_comm 目录）::

  python -X utf8 run_phy_no_ldpc.py --tiny --skip-deepsc
  python -X utf8 run_phy_no_ldpc.py --snr-db -3 0 3 6 9
"""
from __future__ import annotations

import sys
from pathlib import Path


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if "--baseline-coding" not in sys.argv:
        sys.argv.extend(["--baseline-coding", "none"])
    import experiment as exp

    exp.main()
