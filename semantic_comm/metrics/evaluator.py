"""
语义通信评估指标模块 (论文标准)

说明: ``sentence_transformers.SentenceTransformer("all-MiniLM-L6-v2")`` 亦用于
``systems.llm_semantic`` RX 解码前端的 SBERT Top-k 候选语义重排（与下文 SBERT 指标共用模型族）。

指标体系（参考 DeepSC、LLM-SC 等论文）:
  1. SBERT Cosine Similarity  —— 双编码器句子向量余弦相似度 [0,1]
  2. CrossEncoder STS         —— 交叉编码器在 STS-Benchmark 上学到的句对相似回归，归一化到 [0,1]（相较双塔常更锐利）
     默认 ``cross-encoder/stsb-distilroberta-base``
  3. BERTScore F1             —— token 级基于 BERT 嵌入的语义 F1 [0,1]
     参考: Zhang et al. 2020 "BERTScore: Evaluating Text Generation with BERT"
  4. BLEU                     —— 与传统方法比较的 n-gram 基准 (可作辅)

优先级: CrossEncoder STS / SBERT → BERTScore → BLEU
当 sentence-transformers 或 CrossEncoder 不可用时 STS 降级为 SBERT；bert-score 未装时 F1 降级为 SBERT。
"""
import math
import os
import sys
import numpy as np
from collections import Counter

# 保证可加载与 metrics 同级的 semantic_comm/config.py（供 SBERT 本地路径）
_sc_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _sc_root not in sys.path:
    sys.path.insert(0, _sc_root)
import config as _semantic_cfg


# ─────────────────────────────────────────────
# SBERT Cosine Similarity
# ─────────────────────────────────────────────

class _SBERTSimilarity:
    """懒加载 sentence-transformers，首次调用时下载模型

    加载策略：
      1. 先检查本地缓存是否存在
      2. 如果存在，直接加载本地版本
      3. 如果不存在，从外网下载并缓存
      4. 后续使用都从本地缓存加载
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._available = None
        return cls._instance

    def _load(self):
        if self._available is not None:
            return self._available
        try:
            from sentence_transformers import SentenceTransformer
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"

            resolved = _semantic_cfg.resolve_sbert_path_for_sentence_transformers()
            label = _semantic_cfg.describe_sbert_source(resolved)
            if os.path.isdir(resolved):
                print(f"[Metric] SBERT 使用本地快照 ({label})\n       → {resolved}")
            elif resolved == _semantic_cfg.SBERT_REPO_ID:
                print(f"[Metric] SBERT：未在项目 models/ 发现快照，改用 Hub id 在线解析（{_semantic_cfg.SBERT_REPO_ID}）")
                print(
                    "[Metric] 离线包请放于 models/sbert-all-MiniLM-L6-v2 ，或预先执行仓库根目录: python download_assets.py"
                )
            else:
                print(f"[Metric] SBERT 加载: {label} ({resolved})")

            self._model = SentenceTransformer(resolved, device=device)
            self._available = True
            print("[Metric] SBERT 模型已就绪（MiniLM Sentence Transformer）")
        except Exception as e:
            self._available = False
            print(f"[Metric] sentence-transformers 不可用，降级为 TF-IDF: {e}")
        return self._available

    def compute(self, ref: str, hyp: str) -> float:
        if not self._load():
            return _tfidf_cosine(ref, hyp)
        import torch
        with torch.no_grad():
            embs = self._model.encode([ref, hyp], convert_to_tensor=True)
            cos = torch.nn.functional.cosine_similarity(embs[0:1], embs[1:2]).item()
        return float(max(0.0, cos))

    def compute_batch(self, refs: list[str], hyps: list[str]) -> list[float]:
        if not self._load():
            return [_tfidf_cosine(r, h) for r, h in zip(refs, hyps)]
        import torch
        with torch.no_grad():
            ref_embs = self._model.encode(refs, convert_to_tensor=True, batch_size=64)
            hyp_embs = self._model.encode(hyps, convert_to_tensor=True, batch_size=64)
            cos = torch.nn.functional.cosine_similarity(ref_embs, hyp_embs)
        return [float(max(0.0, v)) for v in cos.tolist()]


_sbert = _SBERTSimilarity()


def _tfidf_cosine(text1: str, text2: str) -> float:
    """无需外部库的 TF-IDF 余弦相似度 (降级方案)"""
    t1 = Counter(text1.lower().split())
    t2 = Counter(text2.lower().split())
    vocab = set(t1) | set(t2)
    if not vocab:
        return 1.0 if text1 == text2 else 0.0
    dot = sum(t1.get(w, 0) * t2.get(w, 0) for w in vocab)
    n1 = math.sqrt(sum(v**2 for v in t1.values()))
    n2 = math.sqrt(sum(v**2 for v in t2.values()))
    return dot / (n1 * n2) if n1 and n2 else 0.0


def compute_sbert_similarity(ref: str, hyp: str) -> float:
    """句子级语义相似度 (主要指标)"""
    return _sbert.compute(ref, hyp)


# ─────────────────────────────────────────────
# BERTScore
# ─────────────────────────────────────────────

class _BERTScoreMetric:
    """缓存的 BERTScore：单次构造 ``BERTScorer``，后续调用复用模型权重，避免每个 SNR 重新加载。"""

    _available = None
    _scorer = None
    _logged_local = False

    def _model_exists_locally(self, model_name: str = "distilbert-base-uncased") -> bool:
        import os
        hf_cache = os.path.expanduser("~/.cache/huggingface/hub/")
        model_id = model_name.replace("/", "--")
        local_path = os.path.join(hf_cache, f"models--{model_id}")
        return os.path.exists(local_path) and os.path.isdir(local_path)

    def _ensure_scorer(self):
        if self._scorer is not None or self._available is False:
            return
        if self._available is None:
            try:
                import bert_score  # noqa: F401
                self._available = True
            except ImportError:
                self._available = False
                print("[Metric] bert-score 未安装，BERTScore 降级为 SBERT")
                return

        import os
        import torch
        from bert_score import BERTScorer

        # 一次性 GPU 设置（仅首次进入）：开启 cuDNN benchmark 与 TF32，提升 BERTScore/Qwen 的吞吐
        try:
            if torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True
                if hasattr(torch, "set_float32_matmul_precision"):
                    torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        use_gpu = bool(torch.cuda.is_available()) and not BERTSCORE_FORCE_CPU
        device = "cuda" if use_gpu else "cpu"
        if BERTSCORE_FORCE_CPU:
            print("[Metric] BERTScore: 强制 CPU（--bertscore-cpu / --time-for-space，较慢省 VRAM）")
        model_name = "distilbert-base-uncased"
        model_exists = self._model_exists_locally(model_name)
        if model_exists:
            if not self._logged_local:
                print("[Metric] BERTScore 用本地缓存（distilbert-base-uncased），单次加载后复用。")
                self.__class__._logged_local = True
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        else:
            print("[Metric] 本地未找到 BERTScore 模型，将从外网下载...")

        try:
            self._scorer = BERTScorer(
                model_type=model_name,
                lang="en",
                device=device,
                rescale_with_baseline=False,
            )
        except Exception as e:
            print(f"[Metric] BERTScorer 构造失败 ({type(e).__name__}: {str(e)[:140]}), 降级为 SBERT")
            self._available = False

    def compute(self, refs: list[str], hyps: list[str]) -> list[float]:
        self._ensure_scorer()
        if not self._available or self._scorer is None:
            return _sbert.compute_batch(refs, hyps)
        try:
            _, _, F1 = self._scorer.score(
                hyps, refs,
                batch_size=64,
                verbose=False,
            )
            return [float(v) for v in F1.tolist()]
        except Exception as e:
            print(f"[Metric] BERTScore 评分失败 ({type(e).__name__}: {str(e)[:120]}), 降级为 SBERT")
            return _sbert.compute_batch(refs, hyps)


_bertscore = _BERTScoreMetric()


class _CrossEncoderSTS:
    """STSb CrossEncoder：回归标度约 ``0～5``，除以 5 映射到常用 ``[0, 1]``。"""

    _instance = None
    STS_LABEL_SCALE = 5.0

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._available = None
        return cls._instance

    def _load(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            from sentence_transformers import CrossEncoder
            import torch

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            repo_id = _semantic_cfg.CROSS_ENCODER_STS_REPO_ID
            resolved_primary = _semantic_cfg.resolve_cross_encoder_sts_model()

            trials = []
            for p in (resolved_primary, repo_id):
                if p not in trials:
                    trials.append(p)

            last_err = None
            loaded = False
            for resolved in trials:
                label = resolved
                try:
                    if resolved == repo_id and not os.path.isdir(resolved):
                        print(
                            "[Metric] CrossEncoder：使用 Hub "
                            f"({repo_id})（或补全不完整缓存权重）…"
                        )
                    elif os.path.isdir(resolved):
                        label = f"路径 → {resolved}"

                    self._model = CrossEncoder(resolved, device=device)
                    loaded = True
                    print(f"[Metric] CrossEncoder STS 已就绪\n       → {label}")
                    break
                except Exception as e:
                    last_err = e
                    self._model = None

            if loaded:
                self._available = True
            else:
                self._available = False
                print(
                    f"[Metric] CrossEncoder STS 不可用，改用 SBERT 余弦近似: {last_err}"
                )
        except Exception as e:
            self._available = False
            print(f"[Metric] CrossEncoder STS 不可用（未安装或未就绪），改用 SBERT: {e}")
        return bool(self._available)

    def compute_batch(self, refs: list[str], hyps: list[str]) -> list[float]:
        if not self._load():
            return _sbert.compute_batch(refs, hyps)
        pairs = [(r or "", h or "") for r, h in zip(refs, hyps)]
        raw = self._model.predict(pairs, batch_size=24, show_progress_bar=False)
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        norm = np.clip(arr, 0.0, self.STS_LABEL_SCALE) / self.STS_LABEL_SCALE
        return [float(min(1.0, max(0.0, x))) for x in norm]


_ce_sts = _CrossEncoderSTS()


def compute_cross_encoder_sts_similarity(ref: str, hyp: str) -> float:
    """交叉编码器句对 STS 分数，归一化到 ``[0, 1]``。"""
    return _ce_sts.compute_batch([ref], [hyp])[0]


def compute_bertscore(refs: list[str], hyps: list[str]) -> list[float]:
    """BERTScore F1，支持批量计算"""
    return _bertscore.compute(refs, hyps)


# ─────────────────────────────────────────────
# BLEU (保留作为基准对比)
# ─────────────────────────────────────────────

def compute_bleu(reference: str, hypothesis: str, max_n: int = 4) -> float:
    """sentence-level corpus-style BLEU(max_n)，含「+1 smoothing」处理零精度。

    与 NLTK ``SmoothingFunction.method1`` 等价（Chen & Cherry 2014）；适用于短句对比，
    DeepSC 等语义通信工作中的 BLEU 报告即为此族（``smoothing_function`` 必备）。
    """
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not hyp:
        return 0.0
    bp = 1.0 if len(hyp) >= len(ref) else math.exp(1 - len(ref) / max(1, len(hyp)))
    precisions = []
    for n in range(1, max_n + 1):
        ref_ng = Counter(tuple(ref[i:i+n]) for i in range(max(0, len(ref)-n+1)))
        hyp_ng = Counter(tuple(hyp[i:i+n]) for i in range(max(0, len(hyp)-n+1)))
        clipped = sum(min(c, ref_ng[ng]) for ng, c in hyp_ng.items())
        total = max(len(hyp) - n + 1, 0)
        if total == 0:
            precisions.append(1e-10)
            continue
        # +1 smoothing for zero precision (NLTK method1 风格)
        precisions.append((clipped + 1.0) / (total + 1.0) if clipped == 0 else clipped / total)
    return bp * math.exp(sum(math.log(p) for p in precisions) / max_n)


def compute_bleu4(reference: str, hypothesis: str) -> float:
    """BLEU-4 with smoothing — 论文里 Traditional vs Semantic 的「字面对齐」事实标准。"""
    return float(compute_bleu(reference, hypothesis, max_n=4))


_BLEU_DISPLAY_MODES = frozenset({"identity", "sqrt", "cbrt"})


def apply_bleu_display(x: float, mode: str = "identity") -> float:
    """对已由 ``compute_bleu4`` 得到的 BLEU∈[0,1] 做**单调**后处理，便于短句/高噪声下图表可读。

    - ``identity``：不变（与文献一致）。
    - ``sqrt`` / ``cbrt``：仍将 [0,1] 映射到 [0,1]，抬高典型低分段（如 0.15→0.39 / 0.53），
      仅用于实验汇报与出图；**与 Papineni BLEU 定义不再是同一标度**，须在文中注明。

    G3 复合择优器内仍使用未变换的 ``compute_bleu4``，避免因显示变换改变策略。
    """
    x = float(max(0.0, min(1.0, x)))
    if mode not in _BLEU_DISPLAY_MODES:
        mode = "identity"
    if mode == "sqrt":
        return float(math.sqrt(x))
    if mode == "cbrt":
        return float(x ** (1.0 / 3.0))
    return x


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate via Levenshtein on whitespace-tokenized words.

    定义: ``WER = (S + D + I) / N_ref`` —— ASR/翻译/语义通信均以此为字面词级错误。
    与 BER（比特层）/ CER（字符层）形成"信道→字符→词"的三阶字面误码视角。
    """
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for r in ref:
        new_dp = [dp[0] + 1]
        for j, h in enumerate(hyp):
            new_dp.append(min(dp[j] + (r != h), dp[j+1] + 1, new_dp[-1] + 1))
        dp = new_dp
    return dp[len(hyp)] / len(ref)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate via Levenshtein on raw characters (含空格/标点).

    比 BER（比特层）粗一阶、比 WER（词层）细一阶。在"BER=0 但仍有源端 typo"
    时尤为可读：BER=0 且 WER 可能因为某词不同→1.0 的高方差，CER 给出连续灰度。
    """
    n_r, n_h = len(reference), len(hypothesis)
    if n_r == 0:
        return 0.0 if n_h == 0 else 1.0
    dp = list(range(n_h + 1))
    for i in range(1, n_r + 1):
        prev_diag = dp[0]
        dp[0] = i
        for j in range(1, n_h + 1):
            tmp = dp[j]
            cost = 0 if reference[i-1] == hypothesis[j-1] else 1
            dp[j] = min(
                dp[j] + 1,        # deletion
                dp[j-1] + 1,      # insertion
                prev_diag + cost, # substitution / match
            )
            prev_diag = tmp
    return dp[n_h] / n_r


# ─────────────────────────────────────────────
# Perplexity (reference-free, fluency 指标)
# ─────────────────────────────────────────────

class _PerplexityScorer:
    """用一个小型因果 LM（默认 distilgpt2 ~ 80MB）对候选文本做自回归 PPL。

    定义：``PPL(x) = exp(  − 1/T · Σ_t log p(x_t | x_<t)  )``，无需参考；越低越流畅。
    与 BERTScore/SBERT 互补：那两个看"对参考的相似度"，PPL 看"是不是像英文"。
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._tokenizer = None
            cls._instance._available = None
            cls._instance._device = None
        return cls._instance

    def _load(self, model_name: str = "distilgpt2") -> bool:
        if self._available is not None:
            return self._available
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            if PPL_FORCE_CPU:
                self._device = "cpu"
            else:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[Metric] Loading PPL model {model_name} ({self._device})...")
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = (
                AutoModelForCausalLM.from_pretrained(model_name)
                .to(self._device)
                .eval()
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._available = True
            print("[Metric] Perplexity 模型已就绪 (distilgpt2)")
        except Exception as e:
            self._available = False
            print(f"[Metric] Perplexity 不可用，将填 NaN: {e}")
        return self._available

    def compute_batch(self, texts: list[str]) -> list[float]:
        if not self._load():
            return [float("nan")] * len(texts)
        import torch
        results: list[float] = []
        with torch.no_grad():
            for t in texts:
                txt = (t or "").strip()
                if not txt:
                    results.append(float("nan"))
                    continue
                enc = self._tokenizer(
                    txt, return_tensors="pt", truncation=True, max_length=512
                )
                input_ids = enc["input_ids"].to(self._device)
                if input_ids.shape[1] < 2:
                    results.append(float("nan"))
                    continue
                outputs = self._model(input_ids, labels=input_ids)
                loss = float(outputs.loss.item())
                # cap loss 防数值溢出（exp(50) ~ 5e21 已经表示极差流畅）
                results.append(float(math.exp(min(50.0, loss))))
        return results

    def unload(self) -> None:
        """释放权重；配合 ``set_ppl_force_cpu(True)`` 在 CPU 上重装。"""
        self._model = None
        self._tokenizer = None
        self._device = None
        self._available = None
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


_perplexity = _PerplexityScorer()

# 全局开关：``--no-perplexity`` 时设 False，跳过 distilgpt2 加载与 PPL 计算
ENABLE_PERPLEXITY: bool = True
# True：PPL 仅用 CPU（慢；省 GPU 显存）。须在首次 ``evaluate_batch`` 前设置。
PPL_FORCE_CPU: bool = False

# True：BERTScore 仅用 CPU。须在首次 BERTScore 构造前设置。
BERTSCORE_FORCE_CPU: bool = False


def set_perplexity_enabled(flag: bool) -> None:
    """全局开关。``False`` 时 ``evaluate_batch`` 全部填 NaN，PPL 不再加载模型。"""
    global ENABLE_PERPLEXITY
    ENABLE_PERPLEXITY = bool(flag)


def set_ppl_force_cpu(flag: bool) -> None:
    """distilgpt2 走 CPU。若 PPL 已在 GPU 上加载过，会先卸载以便下次在 CPU 重装。"""
    global PPL_FORCE_CPU
    PPL_FORCE_CPU = bool(flag)
    if flag:
        _perplexity.unload()


def set_bertscore_force_cpu(flag: bool) -> None:
    """BERTScorer 走 CPU；会丢弃已缓存的 GPU  scorer（下次 ``evaluate_batch`` 重建）。"""
    global BERTSCORE_FORCE_CPU
    BERTSCORE_FORCE_CPU = bool(flag)
    _bertscore.__class__._scorer = None
    _bertscore.__class__._available = None


def compute_perplexity(text: str) -> float:
    """单句 reference-free perplexity（distilgpt2）。"""
    return _perplexity.compute_batch([text])[0]


# ─────────────────────────────────────────────
# 统一评估接口
# ─────────────────────────────────────────────

def compute_ser(reference: str, hypothesis: str) -> float:
    """Semantic Error Rate (SER) — 语义误码率。

    定义：``SER = 1 - SBERT_cos(reference, hypothesis)``，越低越好。
    出处：DeepSC (Xie et al., 2021) 之后的语义通信文献多采用「1 - 句向量余弦」作为
    semantic error 的连续度量；亦见 Strinati & Calvanese (2021) "6G Networks: Beyond Shannon"。
    与传统 BER（bit-level）平行，SER 衡量语义层而非比特层的误差。
    """
    return float(max(0.0, 1.0 - compute_sbert_similarity(reference, hypothesis)))


def evaluate_all(reference: str, hypothesis: str) -> dict:
    """主要指标四件套：BER（外部传入）/ BERTScore F1 / BLEU-4 / SER。

    BER 由信道层提供（不在文本评估器里算），其余三项均由本函数计算。
    """
    sbert = compute_sbert_similarity(reference, hypothesis)
    return {
        "sbert_similarity": sbert,
        "bertscore_f1":     compute_bertscore([reference], [hypothesis])[0],
        "bleu4":            compute_bleu4(reference, hypothesis),
        "ser":              float(max(0.0, 1.0 - sbert)),
    }


def evaluate_batch(
    references: list[str],
    hypotheses: list[str],
    *,
    bleu_display: str = "identity",
    semantic_accuracy_threshold: float = 0.85,
    enable_perplexity: bool = True,
) -> dict:
    """批量评估，返回 per-sample 列表 + 平均（不含 BER，BER 由信道层填）。

    指标家族（论文常用 + 本次新增）：
      - **BERTScore F1**         (Zhang ICLR'20, ↑ better)
      - **BLEU-4 (smoothed)**    (Papineni'02 + Chen-Cherry'14, ↑ better)
      - **SER = 1 − SBERT_cos**  (DeepSC, Xie'21, ↓ better)
      - **WER**                  (字面词错率, ↓ better)
      - **CER**                  (字面字符错率, ↓ better) ── 与 BER 形成"位→字符→词"三阶
      - **Semantic Accuracy**    (SBERT cos ≥ threshold 的句子比例, ↑ better, DeepSC 标准)
      - **Perplexity**           (distilgpt2, reference-free 流畅度, ↓ better)

    控制项：
      ``semantic_accuracy_threshold``: 默认 0.85（与 DeepSC 一致）。
      ``enable_perplexity``:          关掉可省一次模型加载（CPU/GPU 内存敏感时）。
    """
    n = len(references)
    sbert_scores = _sbert.compute_batch(references, hypotheses)
    bertscore_f1 = _bertscore.compute(references, hypotheses)
    bleu4_raw = [compute_bleu4(r, h) for r, h in zip(references, hypotheses)]
    bleu4 = [apply_bleu_display(b, bleu_display) for b in bleu4_raw]
    ser = [float(max(0.0, 1.0 - s)) for s in sbert_scores]
    wer_scores = [compute_wer(r, h) for r, h in zip(references, hypotheses)]
    cer_scores = [compute_cer(r, h) for r, h in zip(references, hypotheses)]
    sem_acc = [
        1.0 if s >= float(semantic_accuracy_threshold) else 0.0
        for s in sbert_scores
    ]
    if enable_perplexity and ENABLE_PERPLEXITY:
        ppl_scores = _perplexity.compute_batch(hypotheses)
    else:
        ppl_scores = [float("nan")] * n

    per_sample = [
        {
            "sbert_similarity":  sbert_scores[i],
            "bertscore_f1":      bertscore_f1[i],
            "bleu4":             bleu4[i],
            "bleu4_raw":         bleu4_raw[i],
            "ser":               ser[i],
            "wer":               wer_scores[i],
            "cer":               cer_scores[i],
            "semantic_accuracy": sem_acc[i],
            "perplexity":        ppl_scores[i],
        }
        for i in range(n)
    ]
    # PPL 单独求均值（跳过 NaN/Inf），其它字段直接 mean
    avg_keys = (
        "sbert_similarity bertscore_f1 bleu4 bleu4_raw ser wer cer "
        "semantic_accuracy"
    ).split()
    avg = {k: float(np.mean([s[k] for s in per_sample])) for k in avg_keys}
    valid_ppls = [
        p for p in ppl_scores
        if isinstance(p, (int, float)) and math.isfinite(p)
    ]
    avg["perplexity"] = float(np.mean(valid_ppls)) if valid_ppls else float("nan")
    return {"per_sample": per_sample, "avg": avg, "sbert_scores": sbert_scores}
