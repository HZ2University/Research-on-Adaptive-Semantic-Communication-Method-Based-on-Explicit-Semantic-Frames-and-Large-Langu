"""
本地资源配置管理
定义数据集、模型等资源的本地路径，优先使用本地资源
"""
import os

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 本地资源目录
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# SQuAD 数据集路径
SQUAD_LOCAL_PATH = os.path.join(DATA_DIR, "squad", "squad_validation.json")

# Qwen 模型路径
QWEN_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN_LOCAL_PATH = os.path.join(MODELS_DIR, QWEN_MODEL_NAME.replace("/", "--"))

# SBERT（与 evaluator、RX 重排共用；短名会自动解析为此 Hub id）
SBERT_REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"
SBERT_LEGACY_NAME = "all-MiniLM-L6-v2"
SBERT_LOCAL_DIR = os.path.join(MODELS_DIR, "sbert-all-MiniLM-L6-v2")

# CrossEncoder STS-B（sentence-transformers，与 metrics 共用）
CROSS_ENCODER_STS_REPO_ID = "cross-encoder/stsb-distilroberta-base"
CROSS_ENCODER_LOCAL_DIR = os.path.join(MODELS_DIR, "crossencoder-stsb-distilroberta-base")

# HuggingFace 缓存路径（默认 hub 根）
HF_HOME = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
HF_CACHE_DIR = os.environ.get(
    "HF_HUB_CACHE",
    os.path.join(HF_HOME, "hub"),
)


def resolve_sbert_path_for_sentence_transformers() -> str:
    """供 SentenceTransformer(...) 使用的路径或可在线解析的 Hub id。

    优先级：环境变量 ``SEMANTIC_COMM_SBERT_PATH``（快照目录）、
    项目 ``models/sbert-all-MiniLM-L6-v2``、HF 缓存中的快照、最后是 ``SBERT_REPO_ID``。
    """

    env = os.environ.get("SEMANTIC_COMM_SBERT_PATH", "").strip()
    if env and os.path.isdir(env):
        return env

    if os.path.isfile(os.path.join(SBERT_LOCAL_DIR, "config.json")):
        return SBERT_LOCAL_DIR

    # huggingface_hub：命中缓存时可直接得到快照根目录
    try:
        from huggingface_hub import try_to_load_from_cache as _ttl
    except ImportError:
        _ttl = None  # type: ignore[assignment,misc]
    if _ttl is not None:
        try:
            blob = _ttl(repo_id=SBERT_REPO_ID, filename="config.json")
            if isinstance(blob, str) and os.path.isfile(blob):
                return os.path.dirname(blob)
        except Exception:
            pass

    # Hub 手动扫描（与 try_to_load_from_cache 等价备份）
    for folder in (
        "models--sentence-transformers--all-MiniLM-L6-v2",
        "models--all-MiniLM-L6-v2",
    ):
        snap_root = os.path.join(HF_CACHE_DIR, folder, "snapshots")
        if not os.path.isdir(snap_root):
            continue
        for name in sorted(os.listdir(snap_root)):
            cand = os.path.join(snap_root, name)
            if os.path.isfile(os.path.join(cand, "config.json")):
                return cand

    # 离线无缓存时仍可走 repo id（会触发下载）；由调用处决定提示语
    return SBERT_REPO_ID


def cross_encoder_checkpoint_ok(model_dir: str) -> bool:
    """目录内是否确有 Transformers/CrossEncoder 权重（排除只有 config.json 的残缺快照）。"""
    if not model_dir or not os.path.isdir(model_dir):
        return False
    d = os.path.normpath(model_dir)
    try:
        names = os.listdir(d)
    except OSError:
        return False
    for n in names:
        if n in ("model.safetensors", "pytorch_model.bin"):
            return True
        if n.startswith("model-") and n.endswith(".safetensors"):
            return True
        if n.startswith("pytorch_model-") and ".bin" in n:
            return True
    return False


def resolve_cross_encoder_sts_model() -> str:
    """CrossEncoder(...) 可用的本地目录或可在线解析的 Hub id。

    优先级：``SEMANTIC_COMM_CROSS_ENCODER_PATH`` → ``models/crossencoder-stsb-distilroberta-base``
    → HF 缓存快照 → ``CROSS_ENCODER_STS_REPO_ID``。

    **注意：** 缓存里若快照不完整（常见于中断下载，仅有 config.json 无 *.safetensors），
    本函数会跳过该路径并回退到 Hub id，由 ``CrossEncoder`` 触发补全下载。
    """

    repo_id = CROSS_ENCODER_STS_REPO_ID

    env = os.environ.get("SEMANTIC_COMM_CROSS_ENCODER_PATH", "").strip()
    if env and os.path.isdir(env) and cross_encoder_checkpoint_ok(env):
        return env

    if cross_encoder_checkpoint_ok(CROSS_ENCODER_LOCAL_DIR):
        return CROSS_ENCODER_LOCAL_DIR

    try:
        from huggingface_hub import try_to_load_from_cache as _ttl
    except ImportError:
        _ttl = None  # type: ignore[assignment,misc]
    if _ttl is not None:
        for fname in ("model.safetensors", "pytorch_model.bin"):
            try:
                blob = _ttl(repo_id=repo_id, filename=fname)
                if isinstance(blob, str) and os.path.isfile(blob):
                    parent = os.path.dirname(blob)
                    if cross_encoder_checkpoint_ok(parent):
                        return parent
            except Exception:
                pass

    hub_folder = "models--cross-encoder--stsb-distilroberta-base"
    snap_root = os.path.join(HF_CACHE_DIR, hub_folder, "snapshots")
    if os.path.isdir(snap_root):
        for name in sorted(os.listdir(snap_root)):
            cand = os.path.join(snap_root, name)
            if cross_encoder_checkpoint_ok(cand):
                return cand

    return repo_id


def describe_sbert_source(resolved_path: str) -> str:
    env = os.environ.get("SEMANTIC_COMM_SBERT_PATH", "").strip()
    if env and resolved_path.rstrip("\\/ ") == env.rstrip("\\/ "):
        return "SEMANTIC_COMM_SBERT_PATH"
    if resolved_path.startswith(SBERT_LOCAL_DIR) or resolved_path.endswith(
        "sbert-all-MiniLM-L6-v2"
    ):
        return "项目 models 目录（离线快照）"
    if os.path.normpath(os.path.expanduser(HF_CACHE_DIR)).lower() in os.path.normpath(
        resolved_path
    ).lower():
        return "Hugging Face Hub 缓存"
    if resolved_path == SBERT_REPO_ID or "/" in resolved_path and not os.path.isdir(
        resolved_path
    ):
        return "首次将从 Hub 拉取并写入缓存或 models"
    return "本地快照目录"


def get_squad_path():
    """获取 SQuAD 数据集路径，优先本地"""
    if os.path.exists(SQUAD_LOCAL_PATH):
        return SQUAD_LOCAL_PATH
    return None


def get_qwen_model_path():
    """获取 Qwen 模型路径，优先本地"""
    if os.path.exists(QWEN_LOCAL_PATH):
        return QWEN_LOCAL_PATH
    # 检查 HuggingFace 缓存
    hf_model_path = os.path.join(HF_CACHE_DIR, f"models--{QWEN_MODEL_NAME.replace('/', '--')}")
    if os.path.exists(hf_model_path):
        return hf_model_path
    return None


def ensure_data_dir():
    """确保数据目录存在"""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "squad"), exist_ok=True)


def ensure_models_dir():
    """确保模型目录存在"""
    os.makedirs(MODELS_DIR, exist_ok=True)
