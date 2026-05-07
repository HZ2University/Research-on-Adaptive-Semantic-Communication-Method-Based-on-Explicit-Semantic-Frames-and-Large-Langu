"""
语义通信子系统导出。

``LLMSemanticSystem``：默认整帧 SCv2 二进制五槽 + CRC32；CRC 失败时用闭集或 Top‑k Levenshtein + SBERT。
"""
from .traditional import TraditionalDigitalSystem, HuffmanCodec
from .deep_learning_semantic import DeepLearningSemanticSystem, SimpleVocab
from .llm_semantic import ( 
    LLMSemanticSystem,
    LLMSemanticEncoder,
    SemanticFrame,
    get_receiver_vocabulary,    
)
