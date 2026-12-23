"""Two small models on CPU through onnxruntime. No API key needed.

embed   bge-small-en-v1.5, finds passages with a similar meaning
rerank  ms-marco-MiniLM-L-6-v2, reads question and passage together and scores the match
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=2)
def _load(name: str, max_tokens: int):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODEL_DIR / name / "tokenizer.json"))
    tok.enable_truncation(max_tokens)
    tok.enable_padding()
    return tok, ort.InferenceSession(str(MODEL_DIR / name / "model.onnx"),
                                     providers=["CPUExecutionProvider"])


def _run(sess, enc) -> np.ndarray:
    def col(attr):
        return np.array([getattr(e, attr) for e in enc], dtype=np.int64)
    return sess.run(None, {"input_ids": col("ids"), "attention_mask": col("attention_mask"),
                           "token_type_ids": col("type_ids")})[0]


def embed(texts: list[str], query: bool = False, batch: int = 16) -> np.ndarray:
    tok, sess = _load("embed", 512)
    if query:
        texts = [QUERY_PREFIX + t for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), 384), dtype=np.float32)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        v = _run(sess, tok.encode_batch([texts[j] for j in idx]))[:, 0]
        out[idx] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out


def rerank(question: str, passages: list[str]) -> np.ndarray:
    tok, sess = _load("rerank", 384)
    return _run(sess, tok.encode_batch([(question, p) for p in passages]))[:, 0]


def embed_cached(texts: list[str], path: Path) -> np.ndarray:
    """Embed only texts not seen before, so rebuilding after an edit is quick."""
    import hashlib
    old = dict(np.load(path)) if path.exists() else {}
    keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    todo = {k: t for k, t in zip(keys, texts) if k not in old}
    if todo:
        old.update(zip(todo, embed(list(todo.values()))))
        path.parent.mkdir(exist_ok=True)
        np.savez(path, **{k: old[k] for k in set(keys) | set(old)})
    return np.stack([old[k] for k in keys])
