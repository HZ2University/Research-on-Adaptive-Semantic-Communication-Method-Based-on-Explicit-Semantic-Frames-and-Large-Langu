"""
向后兼容入口：调用三组对比 ``experiment.main()``。

新架构里，每组实验有**自己**的物理层（G1=Hamming、G2=LDPC、G3=LDPC+语义），
不再存在「全局开/关 LDPC」开关；本入口直接转发参数到 ``experiment.main``。
若想换 G1 的弱基线编码，请使用 ``--baseline-coding {hamming74,none}``。

PowerShell 含负 SNR 的小贴士：``--snr-list=-3,0,3`` 等号贴紧；或用 ``--snr-db -3 0 3``。
"""
from __future__ import annotations

import sys
from pathlib import Path


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import experiment as exp

    exp.main()
