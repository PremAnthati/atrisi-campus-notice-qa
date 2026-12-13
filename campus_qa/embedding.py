"""Pinned MiniLM inference using only a tokenizer and a CPU ONNX graph."""

import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer

MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
MODEL_CACHE = Path(__file__).resolve().parents[1] / ".model-cache" / MODEL_REVISION

# Expected bytes are checked before the assets are passed to native parsers.
_MODEL_FILES = {
    "tokenizer.json": ("be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037", 512_000),
    "onnx/model.onnx": ("6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452", 96_000_000),
}


def _model_file(name: str) -> Path:
    expected_hash, max_bytes = _MODEL_FILES[name]
    target = MODEL_CACHE / Path(name).name
    if target.is_file() and target.stat().st_size <= max_bytes:
        with target.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == expected_hash:
                return target

    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{name}"
    with tempfile.TemporaryDirectory(dir=MODEL_CACHE) as directory:
        temporary = Path(directory) / target.name
        total_bytes = 0
        digest = hashlib.sha256()
        with urlopen(url, timeout=15) as response, temporary.open("wb") as file:
            while block := response.read(1024 * 1024):
                total_bytes += len(block)
                if total_bytes > max_bytes:
                    raise ValueError("Model asset exceeded its size limit.")
                file.write(block)
                digest.update(block)
        if digest.hexdigest() != expected_hash:
            raise ValueError("Model asset checksum did not match.")
        temporary.replace(target)
    return target


class MiniLM:
    def __init__(self) -> None:
        # This must be set before ONNX Runtime initializes its telemetry provider.
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
        import onnxruntime as ort

        # Tokenizers and ONNX Runtime load data files without executing repository Python.
        self.tokenizer = Tokenizer.from_file(str(_model_file("tokenizer.json")))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(_model_file("onnx/model.onnx")),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = self.tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.array([row.ids for row in rows], dtype=np.int64),
            "attention_mask": np.array([row.attention_mask for row in rows], dtype=np.int64),
            "token_type_ids": np.array([row.type_ids for row in rows], dtype=np.int64),
        }
        token_vectors = self.session.run(["last_hidden_state"], inputs)[0]
        mask = inputs["attention_mask"][..., None].astype(np.float32)
        pooled = (token_vectors * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)
        return np.ascontiguousarray(pooled / norms, dtype=np.float32)
