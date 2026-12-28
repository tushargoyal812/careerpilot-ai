"""Quantized MiniLM for small CPU instances. Pool one sequence at a time."""
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class CompactEncoder:
    def __init__(self, directory):
        path = Path(directory)
        self.tokenizer = Tokenizer.from_file(str(path / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.model = ort.InferenceSession(str(path / 'model_quint8_avx2.onnx'), opts,
                                          providers=['CPUExecutionProvider'])
        self.lock = Lock()

    def encode(self, texts, normalize_embeddings=True):
        vectors = []
        with self.lock:
            for item in self.tokenizer.encode_batch(texts):
                inputs = dict(input_ids=item.ids, attention_mask=item.attention_mask,
                              token_type_ids=item.type_ids)
                feed = {i.name: np.array([inputs[i.name]], dtype=np.int64)
                        for i in self.model.get_inputs()}
                vector = self.model.run(None, feed)[0][0].mean(axis=0)
                if normalize_embeddings:
                    vector /= max(np.linalg.norm(vector), 1e-12)
                vectors.append(vector)
        return np.stack(vectors)
