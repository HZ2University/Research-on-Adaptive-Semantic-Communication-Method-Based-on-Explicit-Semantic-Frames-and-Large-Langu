"""
单句演示脚本：展示语义通信与传统比特管道通信的差异。

LLM 侧 RX 链路（与 llm_semantic 一致）:
  · 解码前端: 噪声槽位串 → Levenshtein 候选漏斗(词长分桶) → Top-k → SBERT 余弦与其它槽上下文重排
  · 解码后端: LLM(--no-llm 时为规则模板) 将干净语义帧说成整句英文

侧重展示:
  · 低 SNR 下语义层鲁棒性
  · 词面可变、语义等价时的重建
  · SBERT 等指标对「意义接近」敏感
  · 单次运行自动生成对比图表
"""
import sys
import os
import numpy as np
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from channel.awgn_channel import comparison_awgn_channel
from systems.traditional import TraditionalDigitalSystem
from systems.llm_semantic import LLMSemanticSystem
from metrics.evaluator import evaluate_all


_SEP = "─" * 70


def _metric_bar(value: float, width: int = 30) -> str:
    """将 [0,1] 数值渲染为 ASCII 进度条"""
    filled = int(value * width)
    return f"[{'█' * filled}{'░' * (width - filled)}] {value:.4f}"


def demo_single(sentence: str, snr_db: float, use_llm: bool = True,
                model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    np.random.seed(42)
    channel = comparison_awgn_channel(snr_db)

    print(f"\n{'═'*70}")
    print(f"  原始句子 : {sentence}")
    print(f"  信道 SNR : {snr_db:+.1f} dB  (SNR越低噪声越强)")
    print(f"{'═'*70}")

    # ── System 1: 传统数字通信 ────────────────────────────────────
    print("\n【系统 1】传统数字通信  (LDPC + BPSK + AWGN，BP 软译码；无语义理解)")
    trad = TraditionalDigitalSystem()
    bits_orig = trad.text_to_bits(sentence)
    np.random.seed(42)
    bits_rx = channel.transmit_bits(bits_orig)
    ber = float(np.mean(bits_orig != bits_rx))
    received_text = trad.bits_to_text(bits_rx)

    m_trad = evaluate_all(sentence, received_text)
    print(f"  接收文本 : {received_text}")
    print(f"  BER      : {ber:.4f}  ({int(ber*len(bits_orig))}/{len(bits_orig)} bits 出错)")
    print(f"  SBERT 相似度      {_metric_bar(m_trad['sbert_similarity'])}")
    print(f"  CrossEncoder STS  {_metric_bar(m_trad['cross_encoder_sts'])}")
    print(f"  BERTScore F1      {_metric_bar(m_trad['bertscore_f1'])}")

    # ── System 2: LLM 语义通信 ────────────────────────────────────
    print(f"\n【系统 2】LLM 语义通信  (语义帧压缩 + LDPC/BPSK/AWGN | 解码前端 Top-k拼写+SBERT | 解码后端 LLM)")
    llm_sys = LLMSemanticSystem(model_name=model_name, use_llm=use_llm)
    np.random.seed(42)
    out = llm_sys.transmit(sentence, channel)

    m_llm = evaluate_all(sentence, out["reconstructed"])

    frame = out["semantic_frame"]
    print(f"  语义帧提取 :")
    print(f"    intent={frame['intent']}  subj={frame['subject']}  "
          f"verb={frame['verb']}  obj={frame['obj']}  mod={frame['modifiers']}")
    print(f"  压缩传输   : \"{out['compact_tx']}\"")
    print(f"    {len(out['compact_tx'])*8} bits  vs 传统 {out['bits_traditional']} bits  "
          f"(节省 {(1-out['compression_ratio'])*100:.0f}%)")
    print(f"  信道后(含噪): \"{out['noisy_compact']}\"  BER={out['ber']:.4f}")
    print(f"  解码前端后 : \"{out['repaired_compact']}\"  (Top‑k spell + SBERT rerank)")
    print(f"  解码后端    : {out['reconstructed']}  [{out['recon_mode']}]")
    print(f"  SBERT 相似度      {_metric_bar(m_llm['sbert_similarity'])}")
    print(f"  CrossEncoder STS  {_metric_bar(m_llm['cross_encoder_sts'])}")
    print(f"  BERTScore F1      {_metric_bar(m_llm['bertscore_f1'])}")

    # ── 对比摘要 ─────────────────────────────────────────────────
    print(f"\n{_SEP}")
    print(f"  {'指标':<22} {'传统通信':>14} {'LLM语义通信':>14}  {'优势'}")
    print(_SEP)
    rows = [
        ("SBERT相似度",       m_trad["sbert_similarity"], m_llm["sbert_similarity"]),
        ("CrossEncoder STS", m_trad["cross_encoder_sts"], m_llm["cross_encoder_sts"]),
        ("BERTScore F1",     m_trad["bertscore_f1"],     m_llm["bertscore_f1"]),
    ]
    for name, v_trad, v_llm in rows:
        better = v_llm > v_trad
        arrow = "✓ LLM更好" if better else ("= 相当" if abs(v_llm - v_trad) < 0.01 else "  传统更好")
        print(f"  {name:<22} {v_trad:>14.4f} {v_llm:>14.4f}  {arrow}")

    bw_save = (1 - out["compression_ratio"]) * 100
    print(f"\n  带宽节省: {bw_save:.0f}%  (语义帧 {len(out['compact_tx'])*8} bits"
          f" vs 全文 {out['bits_traditional']} bits)")

    print(f"\n  关键洞察:")
    print(f"  · 传统通信: 比特错误直接破坏字符可读性，SBERT↓")
    print(f"  · LLM 语义 RX: 前端先拉回合法词槽(拼写漏斗+语义重排)，后端 LM 再在干净槽上造句→SBERT 更稳")
    print(f"{'═'*70}\n")

    return {
        "snr": snr_db,
        "sentence": sentence,
        "trad_sbert": m_trad["sbert_similarity"],
        "trad_cross_encoder_sts": m_trad["cross_encoder_sts"],
        "trad_bertscore": m_trad["bertscore_f1"],
        "llm_sbert": m_llm["sbert_similarity"],
        "llm_cross_encoder_sts": m_llm["cross_encoder_sts"],
        "llm_bertscore": m_llm["bertscore_f1"],
        "bw_save": bw_save,
    }


def demo_snr_sweep(sentence: str, snr_list: list[float],
                   use_llm: bool = True,
                   model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    """在多个 SNR 下对比两个系统，展示低 SNR 下 LLM 的鲁棒性"""
    print(f"\n{'═'*70}")
    print(f"  SNR 扫描演示: {sentence}")
    print(f"{'═'*70}")
    print(f"  {'SNR':>6}  {'传-SBERT':>10}  {'LLM-SBERT':>10}  {'传-CeSTS':>8}  {'LLM-CeSTS':>9}  {'传统-接收(截断)'}")
    print("─" * 70)

    trad = TraditionalDigitalSystem()
    llm_sys = LLMSemanticSystem(model_name=model_name, use_llm=use_llm)
    results = []

    for snr in snr_list:
        channel = comparison_awgn_channel(snr)
        np.random.seed(0)
        bits_orig = trad.text_to_bits(sentence)
        bits_rx = channel.transmit_bits(bits_orig)
        trad_text = trad.bits_to_text(bits_rx)
        ber = float(np.mean(bits_orig != bits_rx))
        m_trad = evaluate_all(sentence, trad_text)

        np.random.seed(0)
        out = llm_sys.transmit(sentence, channel)
        m_llm = evaluate_all(sentence, out["reconstructed"])

        print(
            f"  {snr:>+5.0f}dB  {m_trad['sbert_similarity']:>10.4f}  {m_llm['sbert_similarity']:>10.4f}  "
            f"{m_trad['cross_encoder_sts']:>8.4f}  {m_llm['cross_encoder_sts']:>9.4f}  {trad_text[:34]}"
        )
        results.append({
            "snr": snr,
            "ber": ber,
            "trad_sbert": m_trad["sbert_similarity"],
            "trad_cross_encoder_sts": m_trad["cross_encoder_sts"],
            "trad_bertscore": m_trad["bertscore_f1"],
            "llm_sbert": m_llm["sbert_similarity"],
            "llm_cross_encoder_sts": m_llm["cross_encoder_sts"],
            "llm_bertscore": m_llm["bertscore_f1"],
        })

    print("─" * 70)
    return results


def generate_comparison_chart(all_results: list[dict]):
    """生成对比图表：SBERT、BERTScore。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    # 配置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    os.makedirs('results', exist_ok=True)

    # 收集所有 SNR 点
    snr_list = sorted(set(r["snr"] for r in all_results if "snr" in r))
    if not snr_list:
        print("警告：没有 SNR 数据，跳过图表生成")
        return

    # 提取各指标数据
    trad_sbert = [next((r.get("trad_sbert", 0) for r in all_results if r.get("snr") == s), 0) for s in snr_list]
    llm_sbert  = [next((r.get("llm_sbert", 0) for r in all_results if r.get("snr") == s), 0) for s in snr_list]

    trad_bertscore = [next((r.get("trad_bertscore", 0) for r in all_results if r.get("snr") == s), 0) for s in snr_list]
    llm_bertscore  = [next((r.get("llm_bertscore", 0) for r in all_results if r.get("snr") == s), 0) for s in snr_list]

    # 计算 LLM 优势区间（LLM > Traditional）
    llm_advantage_sbert = [l > t for l, t in zip(llm_sbert, trad_sbert)]
    llm_advantage_bertscore = [l > t for l, t in zip(llm_bertscore, trad_bertscore)]

    fig = plt.figure(figsize=(14, 6))
    fig.patch.set_facecolor('#fafafa')
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.32)

    TRAD_KW = dict(color='#e74c3c', marker='o', lw=3, ms=9, label='Traditional (BPSK)', zorder=2)
    LLM_KW  = dict(color='#27ae60', marker='^', lw=3.5, ms=10, label='LLM Semantic (Ours)', zorder=3)

    # ① SBERT 相似度
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(snr_list, trad_sbert, **TRAD_KW)
    ax1.plot(snr_list, llm_sbert,  **LLM_KW)
    ax1.fill_between(snr_list, trad_sbert, llm_sbert,
        where=llm_advantage_sbert,
        alpha=0.2, color='#27ae60', label='LLM Advantage', zorder=1)
    # 标记 LLM 优势点
    for i, (snr, adv) in enumerate(zip(snr_list, llm_advantage_sbert)):
        if adv:
            ax1.annotate('★', xy=(snr, llm_sbert[i]), xytext=(0, 10),
                        textcoords='offset points', ha='center', fontsize=16, color='#27ae60', fontweight='bold')
    ax1.set_xlabel('SNR (dB)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('SBERT Cosine Similarity', fontsize=14, fontweight='bold')
    ax1.set_title('SBERT Similarity (Sentence-level Semantics)', fontsize=14, fontweight='bold')
    ax1.set_ylim([-0.05, 1.08])
    ax1.axhline(0.8, color='gray', ls=':', lw=1.5, alpha=0.5, label='Quality threshold (0.8)')
    ax1.legend(fontsize=11, loc='upper left')
    ax1.grid(True, alpha=0.3, ls='--')
    ax1.tick_params(labelsize=11)

    # ② BERTScore F1
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(snr_list, trad_bertscore, **TRAD_KW)
    ax2.plot(snr_list, llm_bertscore,  **LLM_KW)
    ax2.fill_between(snr_list, trad_bertscore, llm_bertscore,
        where=llm_advantage_bertscore,
        alpha=0.2, color='#27ae60', zorder=1)
    # 标记 LLM 优势点
    for i, (snr, adv) in enumerate(zip(snr_list, llm_advantage_bertscore)):
        if adv:
            ax2.annotate('★', xy=(snr, llm_bertscore[i]), xytext=(0, 10),
                        textcoords='offset points', ha='center', fontsize=16, color='#27ae60', fontweight='bold')
    ax2.set_xlabel('SNR (dB)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('BERTScore F1', fontsize=14, fontweight='bold')
    ax2.set_title('BERTScore F1 (Token-level Semantics)', fontsize=14, fontweight='bold')
    ax2.set_ylim([-0.05, 1.08])
    ax2.legend(fontsize=11, loc='upper left')
    ax2.grid(True, alpha=0.3, ls='--')
    ax2.tick_params(labelsize=11)

    fig.suptitle(
        'Semantic Communication System Comparison\n'
        'Traditional BPSK vs LLM Semantic (LDPC soft decode + SemanticFrame; RX Top-k & SBERT)\n'
        '★ marks indicate LLM advantage over Traditional system',
        fontsize=16, fontweight='bold', y=1.05
    )

    plt.savefig('results/comparison_latest.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print(f"\n✓ 图表已保存: results/comparison_latest.png")
    plt.close()


if __name__ == "__main__":
    snr = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    use_llm_flag = "--no-llm" not in sys.argv
    model = next((sys.argv[i+1] for i, a in enumerate(sys.argv)
                  if a == "--model" and i+1 < len(sys.argv)), "Qwen/Qwen2.5-0.5B-Instruct")

    sentences = [
        "the patient needs immediate attention",
        "the meeting has been rescheduled to monday",
        "emergency evacuation is required now",
    ]

    all_results = []

    # 单 SNR 详细演示
    for s in sentences:
        result = demo_single(s, snr, use_llm=use_llm_flag, model_name=model)
        all_results.append(result)

    # SNR 扫描（展示低 SNR 鲁棒性）
    print("\n── SNR 扫描：低信噪比下语义鲁棒性对比 ──")
    sweep_results = demo_snr_sweep(
        "emergency evacuation is required now",
        [-5, 0, 5, 10, 15],
        use_llm=use_llm_flag,
        model_name=model,
    )
    all_results.extend(sweep_results)

    # 生成对比图表
    generate_comparison_chart(all_results)

    # 保存结果为 JSON
    os.makedirs('results', exist_ok=True)
    with open('results/demo_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"✓ 结果已保存: results/demo_results.json")
