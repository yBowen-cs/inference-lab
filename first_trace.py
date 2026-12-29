"""Run one local, synchronous CPU request after an untimed warmup."""
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

if sys.platform == "win32" and (Path(sys.base_prefix) / "conda-meta").is_dir():
    # Anaconda's older C++ runtime fails to initialize ONNX Runtime on this PC.
    # Load the system copy for this process only (LOAD_LIBRARY_SEARCH_SYSTEM32).
    import ctypes
    _msvc = ctypes.WinDLL("msvcp140.dll", winmode=0x800)

import numpy as np
import onnxruntime as ort
import tokenizers

from demo import summarize
from timing import record


MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
FOLDER = Path(__file__).parent / "models" / REVISION
PROMPT = "<|im_start|>user\nCount from one to ten.<|im_end|>\n<|im_start|>assistant\n"
COUNT = 5
THREADS = 4


def prepare():
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    session = ort.InferenceSession(
        str(FOLDER / "model_int8.onnx"), options, providers=["CPUExecutionProvider"]
    )
    tokenizer = tokenizers.Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
    prompt_ids = tokenizer.encode(PROMPT, add_special_tokens=False).ids
    return session, prompt_ids


def new_request(session, prompt_ids):
    """Return a one-token callback with its own initially empty KV cache."""
    generated = []
    ids = np.array([prompt_ids], dtype=np.int64)
    past = 0
    cache = {
        x.name: np.empty((1, x.shape[1], 0, x.shape[3]), dtype=np.float32)
        for x in session.get_inputs() if x.name.startswith("past_key_values.")
    }
    outputs = ["logits"] + [k.replace("past_key_values.", "present.") for k in cache]

    def next_token():
        nonlocal ids, past
        length = past + ids.shape[1]
        logits, *updated = session.run(outputs, {
            "input_ids": ids,
            "attention_mask": np.ones((1, length), dtype=np.int64),
            "position_ids": np.arange(past, length, dtype=np.int64)[None, :],
            **cache,
        })
        token = int(logits[0, -1].argmax())
        cache.update(zip(cache, updated, strict=True))
        past = length
        ids = np.array([[token]], dtype=np.int64)
        generated.append(token)
        return token

    return next_token, generated


def main():
    session, prompt_ids = prepare()
    warmup, _ = new_request(session, prompt_ids)
    warmup()
    warmup()

    next_token, generated = new_request(session, prompt_ids)
    arrivals = record(next_token, COUNT)
    if len(generated) != COUNT or len(arrivals) != COUNT:
        raise ValueError("Expected exactly five generated IDs and five timestamps.")
    metrics = summarize(arrivals)

    trace = {
        "model": MODEL, "revision": REVISION, "weights": "model_int8.onnx",
        "device": "CPU", "threads": THREADS, "kv_dtype": "float32",
        "python": platform.python_version(), "onnxruntime": ort.__version__,
        "numpy": np.__version__, "tokenizers": tokenizers.__version__,
        "batch_size": 1, "prompt_tokens": len(prompt_ids), "tokenization_included": False,
        "warmup_tokens": 2, "decoding": "greedy, fixed length", "output_ids": generated,
        "arrivals_ms": arrivals, "metrics": asdict(metrics),
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path(__file__).parent / "runs" / f"cpu-{stamp}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    print("Measured CPU arrivals (ms)", arrivals)
    print(metrics)
    print("Saved", path)


if __name__ == "__main__":
    main()
