# One local CPU request

Use Python 3.12 in PowerShell from the project root. The offline demo and
starter tests still work without these optional packages.

### Setup once

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 onnxruntime==1.22.1 tokenizers==0.21.4
$rev = '12fd25f77366fa6b3b4b768ec3050bf629380bac'
$url = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/$rev"
New-Item -ItemType Directory -Force -Path "models/$rev"
curl.exe -fL "$url/tokenizer.json" -o "models/$rev/tokenizer.json"
curl.exe -fL "$url/onnx/model_int8.onnx" -o "models/$rev/model_int8.onnx"
```

### How timing works

In [timing.py](timing.py), the first call to `next_token()`
processes the prompt and returns the first output ID. Later calls use the
cached keys and values to generate one more ID each. The `record` function
times each return against the same start using `perf_counter_ns()` and returns elapsed
milliseconds in the format used by [demo.py](demo.py).

### Run one request

```powershell
.\.venv\Scripts\python.exe first_trace.py
```

Loading, tokenization and a two-token warmup happen before timing. The
measured request starts with an empty cache. It uses batch size one and
greedy decoding for five output IDs, including any special tokens. Each
arrival includes the synchronous CPU model call and token selection.
The script saves timings and settings locally under `runs/`. A single
trace is a check of the measurement method.
