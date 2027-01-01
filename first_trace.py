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
WEIGHTS = "model_int8.onnx"
CACHED_WEIGHTS = "model_cached_head.onnx"
PROMPT = "Count from one to ten."
COUNT = 5
THREADS = 4


def load_backend(threads=THREADS, *, weights=WEIGHTS, profile_prefix=None):
    """Load the CPU model and tokenizer once, independently of any request."""
    options = ort.SessionOptions()
    if threads < 1:
        raise ValueError("Use an explicit positive thread count.")
    options.intra_op_num_threads = threads
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    session = ort.InferenceSession(
        str(FOLDER / weights), options, providers=["CPUExecutionProvider"]
    )
    tokenizer = tokenizers.Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
    return session, tokenizer


def encode_prompt(tokenizer, message):
    """Count the chat markers as input tokens, just as the model sees them."""
    prompt = f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"
    return tokenizer.encode(prompt, add_special_tokens=False).ids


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


def measure_request(session, prompt_ids, count):
    """Start with a fresh KV cache and time only the generated tokens."""
    next_token, generated = new_request(session, prompt_ids)
    arrivals = record(next_token, count)
    if len(generated) != count or len(arrivals) != count:
        raise ValueError(f"Expected {count} generated IDs and timestamps.")
    return {
        "prompt_tokens": len(prompt_ids), "output_ids": generated,
        "arrivals_ms": arrivals, "metrics": asdict(summarize(arrivals)),
    }


def settings(threads=THREADS, *, weights=WEIGHTS):
    return {
        "model": MODEL, "revision": REVISION, "weights": weights,
        "device": "CPU", "threads": threads, "kv_dtype": "float32",
        "python": platform.python_version(), "onnxruntime": ort.__version__,
        "numpy": np.__version__, "tokenizers": tokenizers.__version__,
        "batch_size": 1, "tokenization_included": False,
        "decoding": "greedy, fixed length",
    }


def main():
    session, tokenizer = load_backend()
    prompt_ids = encode_prompt(tokenizer, PROMPT)
    warmup, _ = new_request(session, prompt_ids)
    warmup()
    warmup()

    trace = {**settings(), "warmup_tokens": 2, **measure_request(session, prompt_ids, COUNT)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path(__file__).parent / "runs" / f"cpu-{stamp}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    print("Measured CPU arrivals (ms)", trace["arrivals_ms"])
    print(trace["metrics"])
    print("Saved", path)


if __name__ == "__main__":
    main()
