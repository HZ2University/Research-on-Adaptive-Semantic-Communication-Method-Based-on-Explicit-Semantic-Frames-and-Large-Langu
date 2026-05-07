"""
下载脚本：将 SQuAD、SBERT MiniLM（指标与 RX）、Qwen 等下载到仓库本地路径。

SBERT 落盘默认目录：<仓库根>/models/sbert-all-MiniLM-L6-v2，
与 semantic_comm/config.py 中 ``SBERT_LOCAL_DIR`` / ``resolve_sbert_path_for_sentence_transformers`` 一致。
"""
import os
import json
import sys

# 设置编码
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def download_squad_dataset(output_dir="data/squad"):
    """下载 SQuAD v1.1 数据集到本地"""
    os.makedirs(output_dir, exist_ok=True)

    print("[1/3] 下载 SQuAD v1.1 数据集...")
    try:
        from datasets import load_dataset

        # 加载完整的 SQuAD validation 集
        print("  正在加载 SQuAD validation 集...")
        dataset = load_dataset("squad", split="validation")

        # 保存为 JSON 格式
        output_file = os.path.join(output_dir, "squad_validation.json")
        data = {
            "questions": dataset["question"].to_list() if hasattr(dataset["question"], "to_list") else list(dataset["question"]),
            "contexts": dataset["context"].to_list() if hasattr(dataset["context"], "to_list") else list(dataset["context"]),
            "answers": dataset["answers"].to_list() if hasattr(dataset["answers"], "to_list") else list(dataset["answers"]),
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"  OK SQuAD 数据集已保存至 {output_file}")
        print(f"  OK 共 {len(data['questions'])} 个问题")
        return output_file
    except ImportError:
        print("  [错误] 缺少 datasets 库，请运行: pip install datasets")
        return None
    except Exception as e:
        print(f"  [错误] 下载 SQuAD 失败: {e}")
        return None


def download_sbert_mini_model(output_dir="models"):
    """将 SBERT MiniLM 全量快照到 ``models/sbert-all-MiniLM-L6-v2``，供离线加载。"""
    repo_id = "sentence-transformers/all-MiniLM-L6-v2"
    os.makedirs(output_dir, exist_ok=True)
    folder = os.path.join(output_dir, "sbert-all-MiniLM-L6-v2")
    cfg = os.path.join(folder, "config.json")

    print("\n[2/3] 下载 SBERT（all-MiniLM-L6-v2，evaluation + RX Top-k rerank）...")
    if os.path.isfile(cfg):
        print(f"  OK 已存在于 {folder}")
        return folder
    try:
        from huggingface_hub import snapshot_download

        print(f"  目标目录: {folder}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=folder,
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        print("  OK SBERT 已保存；运行实验时将直接读本地目录而非误判为未缓存。")
        return folder
    except ImportError:
        print("  [错误] 缺少 huggingface_hub，请运行: pip install huggingface_hub")
        return None
    except Exception as e:
        print(f"  [错误] 下载 SBERT 失败: {e}")
        return None


def download_qwen_model(model_name="Qwen/Qwen2.5-0.5B-Instruct", output_dir="models"):
    """下载 Qwen 模型到本地"""
    os.makedirs(output_dir, exist_ok=True)

    print("\n[3/3] 下载 Qwen 模型...")
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        model_dir = os.path.join(output_dir, model_name.replace("/", "--"))

        # 检查是否已存在
        if os.path.exists(model_dir):
            print(f"  OK 模型已存在于 {model_dir}")
            return model_dir

        print(f"  正在下载 {model_name}...")
        print(f"  目标目录: {model_dir}")

        # 下载 tokenizer
        print("  下载 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        tokenizer.save_pretrained(model_dir)
        print("  OK tokenizer 已保存")

        # 下载模型
        print("  下载模型权重（这可能需要几分钟）...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )
        model.save_pretrained(model_dir)
        print("  OK 模型已保存")

        print(f"  OK Qwen 模型已保存至 {model_dir}")
        return model_dir
    except ImportError as e:
        print(f"  [错误] 缺少依赖库: {e}")
        print(f"  请运行: pip install transformers torch")
        return None
    except Exception as e:
        print(f"  [错误] 下载 Qwen 模型失败: {e}")
        return None


if __name__ == "__main__":
    print("="*60)
    print("下载语义通信系统所需的数据集和模型")
    print("="*60)

    squad_path = download_squad_dataset()
    sbert_path = download_sbert_mini_model()
    qwen_path = download_qwen_model()

    print("\n" + "=" * 60)
    ok_parts = [(n, p) for n, p in [("SQuAD", squad_path), ("Qwen", qwen_path), ("SBERT", sbert_path)] if p]
    if len(ok_parts) == 3:
        print("OK 所有资源下载完成!")
        for name, path in ok_parts:
            print(f"  {name}: {path}")
    else:
        print("X 部分资源下载失败，请检查网络连接")
    print("="*60)

