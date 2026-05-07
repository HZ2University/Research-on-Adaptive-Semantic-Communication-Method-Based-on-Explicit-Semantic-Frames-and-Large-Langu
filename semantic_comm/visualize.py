"""
三组对比实验可视化：四张主图，三系统折线 + Oracle 上限虚线。

主指标（论文图 + 信道/文本扩展指标）:
  ① BERTScore F1                 — BERT token 对齐 F1 (Zhang et al. ICLR 2020, ↑better)
  ② BLEU-4 (smoothed)            — n-gram 字面对齐 (Papineni 2002 + Chen-Cherry 2014, ↑better)
  ③ SER (Semantic Error Rate)    — = 1 − SBERT_cos (DeepSC, Xie et al. 2021, ↓better)
  ④ BER (Bit Error Rate)          — 信道层比特误码率 (↓better，``{channel}_metrics.png`` 第二行)
  ⑤ Semantic Accuracy           — SBERT cos≥0.85 句比例 (↑better)
  ⑥ Perplexity (distilgpt2)     — 无参考流畅度 log 轴 (↓better)；``--no-perplexity`` 时可为 NaN

旁证：择优偏好 (pick-rate) 柱图；另见 ``compare_*.png`` / ``extra_metrics.png``。
"""
import json
import os
import numpy as np


EXPORT_FIG_DPI = 200  # 投屏/印刷时线宽与字更饱满


def _set_presentation_matplotlib_style(plt) -> None:
    """放大默认字体，避免遗漏元素仍沿用 Matplotlib 小字号。"""
    plt.rcParams.update({
        "font.size": 18,
        "axes.titlesize": 22,
        "axes.labelsize": 21,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 17,
        "figure.titlesize": 24,
    })


SYS_BASELINE = "Baseline (Hamming+AWGN)"
SYS_LDPC = "LDPC (Soft BP)"
SYS_HYBRID = "LDPC + LLM Semantic (Best-of)"
SYS_ORACLE = "Oracle SBERT (upper bound)"


def _prepare_plot_results(all_results: dict, *, include_oracle: bool) -> dict:
    """去掉 ``_`` 前缀元数据；可选剔除 Oracle，使折线/图例/纵轴范围均不含上界曲线。"""
    r = _drop_meta(all_results)
    if not include_oracle:
        r = {k: v for k, v in r.items() if k != SYS_ORACLE}
    return r


_STYLE = {
    SYS_BASELINE: {"color": "#95a5a6", "marker": "o", "ls": "-",  "lw": 2.5},
    SYS_LDPC:     {"color": "#e74c3c", "marker": "s", "ls": "-",  "lw": 2.8},
    SYS_HYBRID:   {"color": "#27ae60", "marker": "^", "ls": "-",  "lw": 3.4},
    SYS_ORACLE:   {"color": "#27ae60", "marker": "*", "ls": "--", "lw": 1.8},
}


# 四元组：(key, short_title, ylabel, "↑"/"↓" higher_better)
_METRIC_CFG = [
    ("bertscore_f1",      "BERTScore F1",
     "BERTScore F1 - BERT token alignment (higher better)", True),
    ("bleu4",             "BLEU-4 (smoothed)",
     "BLEU-4 with smoothing - n-gram lexical match (higher better)", True),
    ("ser",               "SER (Semantic Error Rate)",
     "SER = 1 - SBERT cos - semantic error rate (lower better)", False),
    ("ber",               "BER (Bit Error Rate)",
     "Channel-layer bit error rate (lower better)", False),
    ("cer",               "CER (Character Error Rate)",
     "Char-level Levenshtein / |ref| (lower better)", False),
    ("wer",               "WER (Word Error Rate)",
     "Word-level Levenshtein / |ref| (lower better)", False),
    ("semantic_accuracy", "Semantic Accuracy",
     "Fraction of sentences with SBERT cos >= 0.85 (higher better, DeepSC)", True),
    ("perplexity",        "Perplexity (distilgpt2)",
     "Reference-free fluency, log-scale (lower better)", False),
]


def _metric_cfg_for_bleu_display(bleu_display: str):
    """BLEU 子图轴标题：若在 experiment 中用了 sqrt/cbrt，与 JSON 中 bleu4 一致。"""
    if bleu_display not in ("sqrt", "cbrt"):
        return list(_METRIC_CFG)
    out: list[tuple] = []
    for metric, short, ylabel, higher in _METRIC_CFG:
        if metric != "bleu4":
            out.append((metric, short, ylabel, higher))
            continue
        if bleu_display == "sqrt":
            out.append((
                metric,
                "sqrt(BLEU-4)",
                "sqrt(smoothed BLEU-4) - still in [0,1], monotonic, higher better",
                higher,
            ))
        else:
            out.append((
                metric,
                "cbrt(BLEU-4)",
                "cuberoot(smoothed BLEU-4) - still in [0,1], monotonic, higher better",
                higher,
            ))
    return out


def _compact_ylabel(metric: str, bleu_display: str) -> str:
    """论文/export 用短 y 轴标签（详细说明放 caption）。"""
    if metric == "bleu4":
        if bleu_display == "sqrt":
            return "sqrt(BLEU-4)"
        if bleu_display == "cbrt":
            return "cbrt(BLEU-4)"
        return "BLEU-4"
    return {
        "bertscore_f1": "BERTScore F1",
        "ser": "SER",
        "ber": "BER",
        "cer": "CER",
        "wer": "WER",
        "semantic_accuracy": "Semantic acc.",
        "perplexity": "Perplexity",
    }.get(metric, metric.replace("_", " "))


def _apply_ber_y_axis(ax, all_results: dict, snr_list: list, plt) -> None:
    """BER：默认线性；跨多数量级时改用 log + Mathtext 刻度，避免怪异标签。"""
    import matplotlib.ticker as mticker

    all_y: list[float] = []
    for _sd in all_results.values():
        if not isinstance(_sd, dict):
            continue
        for _x in snr_list:
            _v = _sd.get(_x, {}).get("ber")
            if isinstance(_v, (int, float)) and np.isfinite(_v) and _v >= 0:
                all_y.append(float(_v))
    if not all_y:
        ax.set_ylim(0, 1)
        return
    hi, lo = max(all_y), min(all_y)
    pos = [y for y in all_y if y > 0]
    span_ratio = (hi / max(min(pos), 1e-20)) if pos else 1.0
    if span_ratio > 250 and pos and hi > 0:
        ax.set_yscale("log")
        ax.set_ylim(max(1e-6, min(pos) * 0.7), hi * 1.25)
        ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
    else:
        ax.set_yscale("linear")
        pad = max(1e-6, (hi - lo) * 0.12) if hi > lo else max(1e-6, hi * 0.08)
        ax.set_ylim(max(0.0, lo - pad * 0.25), hi + pad)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(
                lambda v, _: f"{v:.3g}" if (0 < v < 0.01) else f"{v:.2f}"
            )
        )


def _drop_meta(all_results: dict) -> dict:
    return {k: v for k, v in all_results.items() if not str(k).startswith("_")}


def _collect_metric_values(
    all_results: dict,
    snr_list: list,
    metric_keys: list[str],
) -> tuple[list[float], list[float]]:
    xs_all: list[float] = []
    ys_all: list[float] = []
    for sys_data in all_results.values():
        if not isinstance(sys_data, dict):
            continue
        for snr in snr_list:
            if snr not in sys_data:
                continue
            row = sys_data.get(snr, {})
            if not isinstance(row, dict):
                continue
            for metric in metric_keys:
                if metric not in row:
                    continue
                try:
                    y = float(row[metric])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(y):
                    xs_all.append(float(snr))
                    ys_all.append(y)
    return xs_all, ys_all


def _padded_xlim(xs: list[float]) -> tuple[float, float] | None:
    if not xs:
        return None
    lo = min(xs)
    hi = max(xs)
    if lo == hi:
        return lo - 0.5, hi + 0.5
    pad = max(0.25, (hi - lo) * 0.03)
    return lo - pad, hi + pad


def _padded_ylim(ys: list[float], *, clip_01: bool = True) -> tuple[float, float]:
    if not ys:
        return -0.05, 1.05
    lo = float(min(ys))
    hi = float(max(ys))
    if lo == hi:
        pad = max(0.02, abs(lo) * 0.08)
    else:
        pad = max(0.02, (hi - lo) * 0.10)
    y0 = lo - pad
    y1 = hi + pad
    if clip_01:
        y0 = max(0.0, y0)
        y1 = min(1.0, y1)
    if y1 - y0 < 0.08:
        mid = (y0 + y1) / 2
        y0 = mid - 0.04
        y1 = mid + 0.04
        if clip_01:
            if y0 < 0:
                y1 -= y0
                y0 = 0.0
            if y1 > 1:
                y0 -= y1 - 1
                y1 = 1.0
                y0 = max(0.0, y0)
    return y0, y1


def plot_channel_metrics_summary(
    all_results: dict,
    snr_list: list,
    save_dir: str = "results",
    *,
    channel_kind: str = "awgn",
    bleu_display: str = "identity",
    include_oracle: bool = True,
):
    """每个信道一张总览图：2×3 网格。

    上行：BERTScore / BLEU / SER（共享 [0,1] 线性纵轴，便于对比）。
    下行：BER（默认线性轴，避免 symlog 刻度错乱）/ Semantic Accuracy / Perplexity（log，跳过 NaN）。

    Args:
        include_oracle: 为 False 时不绘制 Oracle 虚线，且纵轴范围不计入 Oracle 数值。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _set_presentation_matplotlib_style(plt)
    import matplotlib.gridspec as gridspec
    from matplotlib.ticker import MaxNLocator

    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    import logging
    logging.getLogger("matplotlib").setLevel(logging.ERROR)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    import warnings
    warnings.filterwarnings("ignore", message="Glyph .* missing from font.*")
    warnings.filterwarnings("ignore", message=".*does not have a glyph.*")

    os.makedirs(save_dir, exist_ok=True)
    all_results = _prepare_plot_results(all_results, include_oracle=include_oracle)

    full_cfg = _metric_cfg_for_bleu_display(bleu_display)
    by_key = {m[0]: m for m in full_cfg}
    row1_order = ("bertscore_f1", "bleu4", "ser")
    row2_order = ("ber", "semantic_accuracy", "perplexity")
    row1 = [by_key[k] for k in row1_order]
    row2 = [by_key[k] for k in row2_order]

    def _compact_mcfg(mcfg: tuple) -> tuple:
        metric, short, _ylabel, higher = mcfg
        return (metric, short, _compact_ylabel(metric, bleu_display), higher)

    row1 = [_compact_mcfg(m) for m in row1]
    row2 = [_compact_mcfg(m) for m in row2]

    xs_all, ys_all = _collect_metric_values(all_results, snr_list, list(row1_order))
    xlim = _padded_xlim(xs_all)
    shared_ylim_r1 = _padded_ylim(ys_all, clip_01=True)
    xticks = sorted({float(s) for s in snr_list})

    fig = plt.figure(figsize=(25.0, 13.5))
    fig.patch.set_facecolor("#fafafa")
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.26, hspace=0.40)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]

    sys_order = (
        (SYS_BASELINE, SYS_LDPC, SYS_HYBRID, SYS_ORACLE)
        if include_oracle
        else (SYS_BASELINE, SYS_LDPC, SYS_HYBRID)
    )

    def _finite_pair_rows(metric: str) -> list[tuple[float, float]]:
        pairs: list[tuple[float, float]] = []
        for sys_name in sys_order:
            if sys_name not in all_results:
                continue
            sys_data = all_results[sys_name]
            for s in snr_list:
                if s not in sys_data or metric not in sys_data[s]:
                    continue
                v = sys_data[s][metric]
                if isinstance(v, (int, float)) and np.isfinite(v):
                    pairs.append((float(s), float(v)))
        return pairs

    def draw_panel(
        ax,
        mcfg: tuple,
        *,
        shared_ylim: tuple[float, float] | None,
        y_mode: str,
    ) -> None:
        metric, short, ylabel, higher = mcfg
        ldpc_data = all_results.get(SYS_LDPC, {})
        hyb_data = all_results.get(SYS_HYBRID, {})

        def _pair_ok(s, akey: str, bkey: str) -> bool:
            if s not in ldpc_data or s not in hyb_data:
                return False
            va, vb = ldpc_data[s].get(akey), hyb_data[s].get(bkey)
            if va is None or vb is None:
                return False
            try:
                fa, fb = float(va), float(vb)
            except (TypeError, ValueError):
                return False
            return np.isfinite(fa) and np.isfinite(fb)

        if ldpc_data and hyb_data:
            xs = [
                s for s in snr_list
                if metric in ldpc_data.get(s, {}) and metric in hyb_data.get(s, {})
                and _pair_ok(s, metric, metric)
            ]
            if xs and y_mode != "log_ppl":
                a = np.array([float(ldpc_data[s][metric]) for s in xs], dtype=float)
                b = np.array([float(hyb_data[s][metric]) for s in xs], dtype=float)
                gain_mask = (b > a) if higher else (b < a)
                ax.fill_between(xs, a, b, where=gain_mask, interpolate=True,
                                alpha=0.18, color="#27ae60", zorder=1)
            elif xs and y_mode == "log_ppl":
                a = np.array([float(ldpc_data[s][metric]) for s in xs], dtype=float)
                b = np.array([float(hyb_data[s][metric]) for s in xs], dtype=float)
                ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
                if np.any(ok):
                    xs_a = np.array(xs, dtype=float)
                    gain_mask = ((b > a) if higher else (b < a)) & ok
                    ax.fill_between(xs_a, a, b, where=gain_mask, interpolate=True,
                                    alpha=0.18, color="#27ae60", zorder=1)

        for sys_name in sys_order:
            if sys_name not in all_results:
                continue
            sys_data = all_results[sys_name]
            px: list[float] = []
            py: list[float] = []
            for s in snr_list:
                if s not in sys_data or metric not in sys_data[s]:
                    continue
                v = sys_data[s][metric]
                if not isinstance(v, (int, float)) or not np.isfinite(v):
                    continue
                fv = float(v)
                if y_mode == "log_ppl" and fv <= 0:
                    continue
                px.append(float(s))
                py.append(fv)
            if not py:
                continue
            st = _STYLE[sys_name]
            ax.plot(
                px, py, linestyle=st["ls"], marker=st["marker"],
                color=st["color"], linewidth=st["lw"],
                markersize=17 if st["lw"] >= 3 else 13,
                label=sys_name, zorder=3,
            )

        ax.set_xlabel("SNR (dB)", fontsize=21, fontweight="bold")
        ax.set_ylabel(
            ylabel,
            fontsize=20,
            fontweight="bold",
            labelpad=6,
        )
        ax.set_title(short, fontsize=22, fontweight="bold", pad=6)
        if xlim:
            ax.set_xlim(xlim)
        ax.set_xticks(xticks)
        if shared_ylim is not None:
            ax.set_ylim(shared_ylim)
        elif y_mode == "unit":
            ax.set_ylim(-0.05, 1.05)
        elif y_mode == "linear_ber":
            ys = [y for _, y in _finite_pair_rows(metric) if np.isfinite(y) and y >= 0]
            if ys:
                hi = float(max(ys))
                lo = float(min(ys))
                pad = max(1e-6, (hi - lo) * 0.12) if hi > lo else max(1e-6, hi * 0.08)
                ax.set_ylim(max(0.0, lo - pad * 0.25), hi + pad)
            else:
                ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda v, _: f"{v:.3g}" if v < 0.01 else f"{v:.2f}")
            )
        elif y_mode == "log_ppl":
            ax.set_yscale("log")
            ys = [y for _, y in _finite_pair_rows(metric) if y > 0 and np.isfinite(y)]
            if ys:
                ax.set_ylim(min(ys) * 0.85, max(ys) * 1.15)
            else:
                ax.text(
                    0.5, 0.5, "Perplexity unavailable\n(--no-perplexity or NaN)",
                    ha="center", va="center", transform=ax.transAxes, fontsize=19, color="#7f8c8d",
                )
        try:
            ax.set_box_aspect(0.68)
        except Exception:
            pass
        ax.grid(True, alpha=0.3, linestyle="--", which=("both" if y_mode == "log_ppl" else "major"))
        ax.tick_params(labelsize=18)
        ax.tick_params(axis="x", labelsize=18)
        if y_mode in ("unit", "linear_ber"):
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))

    for c, mcfg in enumerate(row1):
        draw_panel(axes[0][c], mcfg, shared_ylim=shared_ylim_r1, y_mode="unit")
    draw_panel(axes[1][0], row2[0], shared_ylim=None, y_mode="linear_ber")
    draw_panel(axes[1][1], row2[1], shared_ylim=None, y_mode="unit")
    draw_panel(axes[1][2], row2[2], shared_ylim=None, y_mode="log_ppl")

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels,
            loc="lower center",
            ncol=2,
            bbox_to_anchor=(0.5, -0.01),
            fontsize=17,
            frameon=True,
            fancybox=False,
            edgecolor="#d5d5d5",
        )
    ch_title = str(channel_kind).replace("_", " ")
    fig.suptitle(
        f"{ch_title} channel",
        fontsize=26,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.965,
        "Row1: BERTScore F1, BLEU display, SER   |   Row2: BER (linear), semantic acc. (SBERT>=0.85), perplexity (log)",
        ha="center",
        va="top",
        fontsize=16,
        color="#555555",
    )

    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.12, hspace=0.46, wspace=0.30)

    out = os.path.join(save_dir, f"{channel_kind}_metrics.png")
    plt.savefig(
        out,
        dpi=EXPORT_FIG_DPI,
        bbox_inches="tight",
        pad_inches=0.35,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    print(f"[ok] Channel metrics figure saved: {out}")
    return out


def plot_results(
    all_results: dict,
    snr_list: list,
    save_dir: str = "results",
    *,
    bleu_display: str = "identity",
    include_oracle: bool = True,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _set_presentation_matplotlib_style(plt)

    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 抑制 matplotlib 缺字形警告（U+2212/箭头等）；上方文本已替换为 ASCII，剩余偶发字符不再刷屏
    import logging
    logging.getLogger("matplotlib").setLevel(logging.ERROR)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    import warnings
    warnings.filterwarnings("ignore", message="Glyph .* missing from font.*")
    warnings.filterwarnings("ignore", message=".*does not have a glyph.*")

    os.makedirs(save_dir, exist_ok=True)
    all_results = _prepare_plot_results(all_results, include_oracle=include_oracle)
    metric_cfg = _metric_cfg_for_bleu_display(bleu_display)
    sys_order = (
        (SYS_BASELINE, SYS_LDPC, SYS_HYBRID, SYS_ORACLE)
        if include_oracle
        else (SYS_BASELINE, SYS_LDPC, SYS_HYBRID)
    )

    # 四个独立的 figure（论文常用单图引用）
    saved = []
    for metric, short, _, higher in metric_cfg:
        fig, ax = plt.subplots(figsize=(12.0, 7.5))
        fig.patch.set_facecolor("#fafafa")

        # Hybrid 优势阴影：相对 LDPC 强基线的提升
        ldpc_data = all_results.get(SYS_LDPC, {})
        hyb_data = all_results.get(SYS_HYBRID, {})
        if ldpc_data and hyb_data:
            xs = sorted(set(ldpc_data) & set(hyb_data) & set(snr_list))
            xs = [x for x in xs if metric in ldpc_data[x] and metric in hyb_data[x]]
            if xs:
                ldpc_ys = np.array([ldpc_data[x][metric] for x in xs], dtype=float)
                hyb_ys = np.array([hyb_data[x][metric] for x in xs], dtype=float)
                gain_mask = (hyb_ys > ldpc_ys) if higher else (hyb_ys < ldpc_ys)
                ax.fill_between(
                    xs, ldpc_ys, hyb_ys,
                    where=gain_mask,
                    interpolate=True,
                    alpha=0.18, color="#27ae60",
                    label="Hybrid gain", zorder=1,
                )

        # 折线：三/四系统
        for sys_name in sys_order:
            if sys_name not in all_results:
                continue
            sys_data = all_results[sys_name]
            xs = [s for s in snr_list if s in sys_data and metric in sys_data[s]]
            ys = [sys_data[s][metric] for s in xs]
            if not ys:
                continue
            st = _STYLE[sys_name]
            ax.plot(
                xs, ys,
                linestyle=st["ls"], marker=st["marker"], color=st["color"],
                linewidth=st["lw"], markersize=17 if st["lw"] >= 3 else 13,
                label=sys_name, zorder=3,
            )

        _, ys_metric = _collect_metric_values(all_results, snr_list, [metric])
        xlim = _padded_xlim([float(s) for s in snr_list])

        ax.set_xlabel("SNR (dB)", fontsize=21, fontweight="bold")
        ax.set_ylabel(
            _compact_ylabel(metric, bleu_display),
            fontsize=20,
            fontweight="bold",
            labelpad=5,
        )
        ax.set_title(short, fontsize=22, fontweight="bold", pad=5)
        if xlim:
            ax.set_xlim(xlim)
        if snr_list:
            ax.set_xticks(sorted({float(s) for s in snr_list}))

        if metric == "ber":
            _apply_ber_y_axis(ax, all_results, snr_list, plt)
        elif metric == "perplexity":
            ax.set_yscale("log")
            pos_y = [y for y in ys_metric if y > 0 and np.isfinite(y)]
            if pos_y:
                ax.set_ylim(min(pos_y) * 0.85, max(pos_y) * 1.12)
            else:
                ax.set_ylim(1e-6, 1)
        elif metric in ("wer", "cer"):
            all_y = []
            for _sn, _sd in all_results.items():
                if not isinstance(_sd, dict):
                    continue
                for _x in snr_list:
                    _v = _sd.get(_x, {}).get(metric)
                    if isinstance(_v, (int, float)) and np.isfinite(_v):
                        all_y.append(float(_v))
            if all_y:
                ymax = max(1.05, max(all_y) * 1.1)
                ax.set_ylim([-0.02, ymax])
            else:
                ax.set_ylim([-0.02, 1.5])
        elif ys_metric:
            lo, hi = _padded_ylim(ys_metric, clip_01=True)
            ax.set_ylim(lo, hi)
        else:
            ax.set_ylim(-0.05, 1.05)

        ax.grid(True, alpha=0.3, linestyle="--", which="both")
        ax.legend(
            fontsize=17,
            loc="lower right" if higher else "upper right",
            framealpha=0.92,
        )
        ax.tick_params(labelsize=18)

        out = os.path.join(save_dir, f"compare_{metric}.png")
        plt.savefig(
            out,
            dpi=EXPORT_FIG_DPI,
            bbox_inches="tight",
            pad_inches=0.32,
            facecolor=fig.get_facecolor(),
        )
        plt.close(fig)
        print(f"[ok] compare_{metric}.png -> {out}")
        saved.append(out)

    # 三合一总览（前三主图：BERTScore / BLEU-4 / SER；BER 单独已在上方导出）
    _plot_combined(all_results, snr_list, save_dir, bleu_display=bleu_display, include_oracle=include_oracle)
    # 新增四合一总览：CER / WER / Semantic Accuracy / Perplexity
    _plot_extras_combined(all_results, snr_list, save_dir, include_oracle=include_oracle)
    # 择优偏好（pick rate）
    _plot_pick_rate(all_results, snr_list, save_dir)

    return saved


def _plot_combined(
    all_results: dict,
    snr_list: list,
    save_dir: str,
    *,
    bleu_display: str = "identity",
    include_oracle: bool = True,
):
    """三合一对比图：BERTScore / BLEU-4 / SER（去掉 BER，BER 在 ``compare_ber.png`` 单独成图）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _set_presentation_matplotlib_style(plt)
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(27.0, 9.0))
    fig.patch.set_facecolor("#fafafa")
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.28)
    axes = [fig.add_subplot(gs[0, c]) for c in range(3)]

    # 固定为 BERTScore / BLEU-4 / SER 这三张论文主图（其余指标用 compare_*.png + extras 图）
    _CORE = ("bertscore_f1", "bleu4", "ser")
    cfg = [m for m in _metric_cfg_for_bleu_display(bleu_display) if m[0] in _CORE]
    cfg.sort(key=lambda x: _CORE.index(x[0]))
    all_core_ys: list[float] = []
    for metric, *_rest in cfg:
        _, ys = _collect_metric_values(all_results, snr_list, [metric])
        all_core_ys.extend(ys)
    shared_ylim = _padded_ylim(all_core_ys, clip_01=True) if all_core_ys else (-0.05, 1.05)
    xlim = _padded_xlim([float(s) for s in snr_list])
    xticks = sorted({float(s) for s in snr_list})
    sys_order = (
        (SYS_BASELINE, SYS_LDPC, SYS_HYBRID, SYS_ORACLE)
        if include_oracle
        else (SYS_BASELINE, SYS_LDPC, SYS_HYBRID)
    )

    for ax, (metric, short, _ylabel, higher) in zip(axes, cfg):
        ldpc_data = all_results.get(SYS_LDPC, {})
        hyb_data = all_results.get(SYS_HYBRID, {})
        if ldpc_data and hyb_data:
            xs = [s for s in snr_list if s in ldpc_data and s in hyb_data
                  and metric in ldpc_data[s] and metric in hyb_data[s]]
            if xs:
                a = np.array([ldpc_data[s][metric] for s in xs], dtype=float)
                b = np.array([hyb_data[s][metric] for s in xs], dtype=float)
                gain_mask = (b > a) if higher else (b < a)
                ax.fill_between(xs, a, b, where=gain_mask, interpolate=True,
                                alpha=0.18, color="#27ae60", zorder=1)

        for sys_name in sys_order:
            if sys_name not in all_results:
                continue
            sys_data = all_results[sys_name]
            xs = [s for s in snr_list if s in sys_data and metric in sys_data[s]]
            ys = [sys_data[s][metric] for s in xs]
            if not ys:
                continue
            st = _STYLE[sys_name]
            ax.plot(xs, ys, linestyle=st["ls"], marker=st["marker"],
                    color=st["color"], linewidth=st["lw"],
                    markersize=17 if st["lw"] >= 3 else 13,
                    label=sys_name, zorder=3)

        ax.set_xlabel("SNR (dB)", fontsize=20, fontweight="bold")
        ax.set_ylabel(
            _compact_ylabel(metric, bleu_display),
            fontsize=19,
            fontweight="bold",
            labelpad=4,
        )
        ax.set_title(short, fontsize=21, fontweight="bold", pad=5)
        if xlim:
            ax.set_xlim(xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(shared_ylim)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.tick_params(labelsize=18)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels,
            loc="lower center",
            ncol=2,
            bbox_to_anchor=(0.5, -0.02),
            fontsize=17,
            frameon=True,
            fancybox=False,
            edgecolor="#d5d5d5",
        )
    fig.suptitle(
        "Baseline vs LDPC vs LDPC+LLM Semantic (best-of)",
        fontsize=24,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.94,
        "BERTScore F1, BLEU display, SER — share y-range for visual comparison",
        ha="center",
        va="top",
        fontsize=16,
        color="#555555",
    )

    fig.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.16, wspace=0.28)

    out = os.path.join(save_dir, "semantic_comparison.png")
    plt.savefig(
        out,
        dpi=EXPORT_FIG_DPI,
        bbox_inches="tight",
        pad_inches=0.35,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    print(f"[ok] semantic_comparison.png -> {out}")


def _plot_extras_combined(
    all_results: dict,
    snr_list: list,
    save_dir: str,
    *,
    include_oracle: bool = True,
):
    """四合一新指标图：CER / WER / Semantic Accuracy / Perplexity。

    PPL 用 log scale；其它 [0,1] 或自适应。绿色阴影：G3 相对 LDPC 的提升带。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _set_presentation_matplotlib_style(plt)
    import matplotlib.gridspec as gridspec

    _EXTRAS = [
        ("cer",               "CER (Character Error Rate)",      None, False),
        ("wer",               "WER (Word Error Rate)",           None, False),
        ("semantic_accuracy", "Semantic Accuracy",               None, True),
        ("perplexity",        "Perplexity (distilgpt2)",         None, False),
    ]

    # 至少有一条系统给出新指标值，才画图
    has_extras = any(
        any(
            isinstance(v, (int, float)) and np.isfinite(v)
            for sd in all_results.values() if isinstance(sd, dict)
            for row in sd.values() if isinstance(row, dict)
            for v in [row.get(metric)]
        )
        for metric, *_ in _EXTRAS
    )
    if not has_extras:
        return

    fig = plt.figure(figsize=(28.0, 8.0))
    fig.patch.set_facecolor("#fafafa")
    gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.30)
    axes = [fig.add_subplot(gs[0, c]) for c in range(4)]

    xlim = _padded_xlim([float(s) for s in snr_list])
    xticks = sorted({float(s) for s in snr_list})
    sys_order = (
        (SYS_BASELINE, SYS_LDPC, SYS_HYBRID, SYS_ORACLE)
        if include_oracle
        else (SYS_BASELINE, SYS_LDPC, SYS_HYBRID)
    )

    for ax, (metric, short, _ylabel_unused, higher) in zip(axes, _EXTRAS):
        ldpc_data = all_results.get(SYS_LDPC, {})
        hyb_data = all_results.get(SYS_HYBRID, {})
        if ldpc_data and hyb_data:
            xs = [s for s in snr_list if s in ldpc_data and s in hyb_data
                  and metric in ldpc_data[s] and metric in hyb_data[s]
                  and np.isfinite(float(ldpc_data[s][metric]))
                  and np.isfinite(float(hyb_data[s][metric]))]
            if xs:
                a = np.array([ldpc_data[s][metric] for s in xs], dtype=float)
                b = np.array([hyb_data[s][metric] for s in xs], dtype=float)
                gain_mask = (b > a) if higher else (b < a)
                ax.fill_between(xs, a, b, where=gain_mask, interpolate=True,
                                alpha=0.18, color="#27ae60", zorder=1)

        for sys_name in sys_order:
            if sys_name not in all_results:
                continue
            sys_data = all_results[sys_name]
            xs = []
            ys = []
            for s in snr_list:
                if s not in sys_data or metric not in sys_data[s]:
                    continue
                v = sys_data[s][metric]
                if isinstance(v, (int, float)) and np.isfinite(v):
                    xs.append(s)
                    ys.append(float(v))
            if not ys:
                continue
            st = _STYLE[sys_name]
            ax.plot(xs, ys, linestyle=st["ls"], marker=st["marker"],
                    color=st["color"], linewidth=st["lw"],
                    markersize=17 if st["lw"] >= 3 else 13,
                    label=sys_name, zorder=3)

        ax.set_xlabel("SNR (dB)", fontsize=20, fontweight="bold")
        ax.set_ylabel(
            _compact_ylabel(metric, "identity"),
            fontsize=19,
            fontweight="bold",
            labelpad=4,
        )
        ax.set_title(short, fontsize=21, fontweight="bold", pad=5)
        if xlim:
            ax.set_xlim(xlim)
        ax.set_xticks(xticks)
        if metric == "perplexity":
            ax.set_yscale("log")
        elif metric in ("wer", "cer"):
            all_y = []
            for sd in all_results.values():
                if not isinstance(sd, dict):
                    continue
                for s in snr_list:
                    v = sd.get(s, {}).get(metric)
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        all_y.append(float(v))
            ymax = max(1.05, (max(all_y) * 1.1) if all_y else 1.05)
            ax.set_ylim([-0.02, ymax])
        else:
            ax.set_ylim([-0.05, 1.05])
        ax.grid(True, alpha=0.3, linestyle="--", which="both")
        ax.tick_params(labelsize=18)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels,
            loc="lower center",
            ncol=2,
            bbox_to_anchor=(0.5, -0.03),
            fontsize=17,
            frameon=True,
            fancybox=False,
            edgecolor="#d5d5d5",
        )
    fig.suptitle(
        "Extra: CER / WER / Semantic acc. / Perplexity",
        fontsize=24,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.935,
        "CER/WER: lower better. Semantic acc.: SBERT>=0.85 fraction. PPL: log scale, lower better.",
        ha="center",
        va="top",
        fontsize=16,
        color="#555555",
    )
    fig.subplots_adjust(left=0.055, right=0.99, top=0.78, bottom=0.18, wspace=0.28)

    out = os.path.join(save_dir, "extra_metrics.png")
    plt.savefig(
        out,
        dpi=EXPORT_FIG_DPI,
        bbox_inches="tight",
        pad_inches=0.35,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    print(f"[ok] extra_metrics.png -> {out}")


def _plot_pick_rate(all_results: dict, snr_list: list, save_dir: str):
    """G3 PPL 选择 LDPC vs Semantic 的频率（堆叠柱图）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _set_presentation_matplotlib_style(plt)

    hyb = all_results.get(SYS_HYBRID, {})
    if not hyb or not snr_list:
        return
    xs = [s for s in snr_list if s in hyb and "pick_ldpc" in hyb[s]]
    if not xs:
        return

    p_ldpc   = [hyb[s]["pick_ldpc"] for s in xs]
    p_repair = [hyb[s].get("pick_repair", 0.0) for s in xs]
    p_frame  = [hyb[s].get("pick_frame_repair", 0.0) for s in xs]
    p_sem    = [hyb[s].get("pick_semantic", 0.0) for s in xs]

    xlim = _padded_xlim([float(x) for x in xs])

    fig, ax = plt.subplots(figsize=(13.0, 7.5))
    fig.patch.set_facecolor("#fafafa")
    width = 0.7
    ax.bar(xs, p_ldpc, width, color="#e74c3c", label="LDPC literal")
    b1 = list(p_ldpc)
    ax.bar(xs, p_repair, width, bottom=b1, color="#f39c12", label="LM-Repair (mask+fill)")
    b2 = [a + b for a, b in zip(b1, p_repair)]
    ax.bar(xs, p_frame, width, bottom=b2, color="#3498db", label="Frame-Repair (anchor)")
    b3 = [a + b for a, b in zip(b2, p_frame)]
    ax.bar(xs, p_sem, width, bottom=b3, color="#27ae60", label="LLM Semantic")

    ax.set_xlabel("SNR (dB)", fontsize=20, fontweight="bold")
    ax.set_ylabel("Pick rate", fontsize=20, fontweight="bold")
    ax.set_title("Composite best-of: which candidate wins vs SNR", fontsize=21, fontweight="bold", pad=6)
    ax.set_ylim([0, 1.0])
    if xlim:
        ax.set_xlim(xlim)
    ax.set_xticks(xs)
    ax.legend(fontsize=17, loc="upper right", ncol=2, framealpha=0.94)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.tick_params(labelsize=18)

    out = os.path.join(save_dir, "best_of_pick_rate.png")
    plt.savefig(out, dpi=EXPORT_FIG_DPI, bbox_inches="tight", pad_inches=0.32, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[ok] best_of_pick_rate.png -> {out}")


def plot_from_file(
    result_path: str = "results/experiment_results.json",
    *,
    include_oracle: bool = True,
):
    with open(result_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    meta = raw.get("_meta") or {}
    bleu_display = meta.get("bleu_display", "identity")
    if isinstance(bleu_display, str) and bleu_display not in ("identity", "sqrt", "cbrt"):
        bleu_display = "identity"
    raw.pop("_meta", None)
    all_results = {
        sys_name: {float(k): v for k, v in sd.items()}
        for sys_name, sd in raw.items()
    }
    snr_list = sorted(next(iter(all_results.values())).keys())
    # 把图落到 JSON 所在目录，避免多组实验互相覆盖
    save_dir = os.path.dirname(os.path.abspath(result_path)) or "results"
    plot_results(
        all_results,
        snr_list,
        save_dir=save_dir,
        bleu_display=bleu_display,
        include_oracle=include_oracle,
    )


def replot_all_results(
    results_dir: str = "results",
    *,
    include_oracle: bool = True,
) -> None:
    """刷新 ``results`` 下主实验与各信道 JSON 对应的全部导出图（紧凑排版一致）。"""
    root = os.path.abspath(results_dir)
    channel_dirs = ("awgn", "burst", "impulsive", "block_erasure")

    def _load(p: str) -> tuple[dict, list, dict, str]:
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
        meta = raw.get("_meta") or {}
        bleu_display = meta.get("bleu_display", "identity")
        if bleu_display not in ("identity", "sqrt", "cbrt"):
            bleu_display = "identity"
        raw.pop("_meta", None)
        all_results = {
            sys_name: {float(k): v for k, v in sd.items()}
            for sys_name, sd in raw.items()
        }
        if not all_results:
            return {}, [], meta, bleu_display
        snr_list = sorted(next(iter(all_results.values())).keys())
        return all_results, snr_list, meta, bleu_display

    primary = os.path.join(root, "experiment_results.json")
    if os.path.isfile(primary):
        ar, snr, _meta, bleu = _load(primary)
        if ar:
            plot_results(
                ar, snr, save_dir=root, bleu_display=bleu,
                include_oracle=include_oracle,
            )

    for ch in channel_dirs:
        sub = os.path.join(root, ch, "experiment_results.json")
        if not os.path.isfile(sub):
            continue
        ar, snr, meta, bleu = _load(sub)
        if not ar:
            continue
        ck = meta.get("channel_kind") or ch
        plot_channel_metrics_summary(
            ar, snr, save_dir=root, channel_kind=str(ck), bleu_display=bleu,
            include_oracle=include_oracle,
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="从 experiment_results.json 重绘导出图。")
    ap.add_argument(
        "path",
        nargs="?",
        default=None,
        help="单个 JSON 路径；与 --replot-all 联用时为 results 根目录",
    )
    ap.add_argument(
        "--replot-all",
        action="store_true",
        help="刷新该目录下主 JSON 与各信道子目录中的图",
    )
    ap.add_argument(
        "--plot-no-oracle",
        action="store_true",
        help="图中不绘制 Oracle 上限曲线（JSON 可仍含 Oracle 数据）",
    )
    args = ap.parse_args()
    inc_ora = not args.plot_no_oracle
    if args.replot_all:
        replot_all_results(args.path or "results", include_oracle=inc_ora)
    else:
        plot_from_file(
            args.path or "results/experiment_results.json",
            include_oracle=inc_ora,
        )
