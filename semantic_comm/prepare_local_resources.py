#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
本地资源准备脚本
1. 生成示例 SQuAD 数据集（如果没有网络）
2. 检查本地模型是否存在
3. 提示用户需要下载的资源

LLM 语义通信另需（见 semantic_comm/requirements.txt）：wordfreq、sentence-transformers（与 RX 槽位 SBERT 重排共用 MiniLM）。
"""
import os
import json
import sys

def create_sample_squad_dataset():
    """创建示例 SQuAD 数据集（用于离线测试）"""
    data_dir = os.path.join(os.path.dirname(__file__), "data", "squad")
    os.makedirs(data_dir, exist_ok=True)

    squad_file = os.path.join(data_dir, "squad_validation.json")

    # 如果已存在，跳过
    if os.path.exists(squad_file):
        print(f"OK SQuAD 数据集已存在: {squad_file}")
        return squad_file

    # 创建示例数据集
    sample_data = {
        "questions": [
            "What is the capital of France?",
            "Who wrote Romeo and Juliet?",
            "What is the largest planet in our solar system?",
            "When was the Declaration of Independence signed?",
            "What is the chemical symbol for gold?",
            "How many continents are there?",
            "What is the smallest country in the world?",
            "Who painted the Mona Lisa?",
            "What is the speed of light?",
            "How many bones are in the human body?",
            "What is the deepest ocean trench?",
            "Who invented the telephone?",
            "What is the highest mountain in the world?",
            "How many strings does a violin have?",
            "What is the currency of Japan?",
            "Who was the first President of the United States?",
            "What is the largest desert in the world?",
            "How many sides does a hexagon have?",
            "What is the boiling point of water?",
            "Who composed the Ninth Symphony?",
        ],
        "contexts": ["sample"] * 20,
        "answers": [{"text": ["Paris"], "answer_start": [0]}] * 20,
    }

    with open(squad_file, "w", encoding="utf-8") as f:
        json.dump(sample_data, f, indent=2, ensure_ascii=False)

    print(f"OK 创建示例 SQuAD 数据集: {squad_file}")
    print(f"   包含 {len(sample_data['questions'])} 个问题")
    return squad_file


def check_local_resources():
    """检查本地资源"""
    print("\n" + "="*60)
    print("检查本地资源")
    print("="*60)

    # 检查 SQuAD 数据集
    squad_file = os.path.join(os.path.dirname(__file__), "data", "squad", "squad_validation.json")
    if os.path.exists(squad_file):
        with open(squad_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"OK SQuAD 数据集: {squad_file}")
        print(f"   包含 {len(data.get('questions', []))} 个问题")
    else:
        print(f"X SQuAD 数据集不存在: {squad_file}")
        print(f"  请运行: python download_assets.py")

    models_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "models"))

    # SBERT MiniLM（与 metrics / RX 共用）
    sbert_proj = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "models", "sbert-all-MiniLM-L6-v2")
    )
    if os.path.isfile(os.path.join(sbert_proj, "config.json")):
        print(f"OK SBERT MiniLM（项目 models/）: {sbert_proj}")
    else:
        print(f"X SBERT MiniLM 未在 models/sbert-all-MiniLM-L6-v2 找到配置文件")
    qwen_model_dir = os.path.join(models_dir, "Qwen--Qwen2.5-0.5B-Instruct")
    if os.path.exists(qwen_model_dir):
        print(f"OK Qwen 模型: {qwen_model_dir}")
    else:
        print(f"X Qwen 模型不存在: {qwen_model_dir}")
        print(f"  请运行: python download_assets.py")

    # 检查 HuggingFace 缓存
    hf_cache = os.path.expanduser("~/.cache/huggingface/hub/")
    hf_qwen = os.path.join(hf_cache, "models--Qwen--Qwen2.5-0.5B-Instruct")
    if os.path.exists(hf_qwen):
        print(f"OK HuggingFace 缓存中的 Qwen 模型: {hf_qwen}")
    else:
        print(f"X HuggingFace 缓存中没有 Qwen 模型")

    print("="*60)


if __name__ == "__main__":
    # 创建示例数据集
    create_sample_squad_dataset()

    # 检查资源
    check_local_resources()

    print("\n提示:")
    print("  1. 如果要使用完整的 SQuAD 数据集，请运行: python download_assets.py")
    print("  2. SBERT MiniLM（指标+RX）: 同上脚本会拉到 <仓库>/models/sbert-all-MiniLM-L6-v2/")
    print("  3. 如果要使用 Qwen 模型，请确保已安装: pip install transformers torch")
    print("  4. 运行实验: python -X utf8 experiment.py --quick")
