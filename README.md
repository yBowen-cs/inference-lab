# inference-lab
**01 / Start here** · LLM inference performance

How much time does a user spend waiting for the first token, and how fast does the rest arrive? Start with one request, then vary prompt length, batch size and precision.

## First five minutes
From this folder, use Python 3.10+ with no packages or GPU. On Windows, `py` also works in place of `python` if the Python launcher is installed.

```sh
python demo.py
python -m unittest discover -s tests -v
```

The example has five output tokens at 120, 140, 160, 180 and 200 ms after submission. That gives 120 ms to first token, 50 tokens/s during decode and 25 tokens/s overall. These numbers come from a synthetic trace. No model has run yet.

**Try it.** Predict what changes if you add 80 ms to every timestamp. Edit the list, run again and explain why four intervals represent five tokens.

## First Codex prompt

> Run the starter tests. Walk me through TTFT and the two rates using the example. Check my local Python, GPU and available memory. Help me record one real CPU or GPU inference trace with a small open model. Let me implement the timing loop and review it with me. Stop once the first trace is valid.

## Milestones

1. **Real baseline.** Separate loading and warmup from timed requests. Use a monotonic clock and count generated tokens, excluding the prompt. Record model revision, device, dtype, package versions and decoding settings. Distinguish token events from text chunks.
2. **Controlled experiment.** Compare two prompt lengths on one backend with fixed output length. Repeat runs, save raw traces and plot median TTFT and decode speed. State whether tokenization is included. Synchronize asynchronous GPU work where appropriate.
3. **Optimization.** Profile a bottleneck. Test one change to cache use, precision or batching. Report memory and quality alongside speed. Include a reproducible command and a negative result if applicable.
4. **Handoff to tensorcore-rtl.** Pick one small projection shape from the workload. Record its dimensions, signed data range and arithmetic assumptions. Generate synthetic matrices for the hardware reference.

A good first release has a reproducible real-model baseline, tests and one measured comparison. Keep model weights and private prompts out of Git.

## Run the prompt-length experiment

Follow [the CPU setup](FIRST_TRACE.md) once. From the project root in
PowerShell, run the experiment and watch each pair finish. The plot command
uses a Python environment with Matplotlib (tested with 3.8.4). On this
machine the base Python already includes it.

```powershell
.\.venv\Scripts\python.exe benchmark.py
$run = Get-ChildItem runs -Directory -Filter 'lengths-*' | Sort-Object Name -Descending | Select-Object -First 1
python plot_results.py (Join-Path $run.FullName 'results.json')
```

[benchmark.py](benchmark.py) adds 62 copies of an eight-token sentence
before the same question. It checks the lengths after tokenization, including
chat markers. One SmolLM2-135M INT8 CPU session uses four threads and batch
size one. Each length gets a two-token warmup. The ten measured pairs
alternate which length runs first. Every request starts with an empty KV
cache and generates 32 IDs greedily, even if a stop token appears.

Loading, tokenization, warmup and file writes are outside the timer.
Each request's first timestamp gives TTFT. The next 31 intervals give
decode speed. Each metric is summarized by its median across requests.
The local run folder contains raw timestamps and settings in `results.json`
and a plot of individual requests and medians in `comparison.png`.

### Measured CPU example

One run on an Intel Core i9-13900H with ONNX Runtime 1.22.1 gave these medians.

| Input tokens | TTFT (ms) | Decode (tokens/s) | End to end (tokens/s) |
| ---: | ---: | ---: | ---: |
| 16 | 82.34 | 16.73 | 16.47 |
| 512 | 1361.21 | 12.56 | 8.51 |

The longer prompt increased the wait for the first token in every pair.
Decode speeds overlapped across the two lengths. These timings alone
cannot identify whether memory bandwidth or computation limited the CPU.

## Milestone 3, step 1 — CPU thread scaling

Predict the effect of doubling ONNX Runtime's intra-op thread count from
four to eight. Can the model generate twice as many tokens per second?

Use [the CPU setup](FIRST_TRACE.md) and the same plotting environment as
above. The optional psutil package measures resident memory. Run the
profiler separately so its overhead stays out of the timing comparison.

```powershell
.\.venv\Scripts\python.exe -m pip install psutil==7.0.0
.\.venv\Scripts\python.exe thread_scaling.py
$run = Get-ChildItem runs -Directory -Filter 'threads-*' | Sort-Object Name -Descending | Select-Object -First 1
python plot_results.py (Join-Path $run.FullName 'results.json')
.\.venv\Scripts\python.exe profile_decode.py
```

[thread_scaling.py](thread_scaling.py) keeps four model processes resident,
one per setting, and submits one request at a time. Each process warms up
on two generated tokens. Eight rounds balance each setting's position in
the order. Each measured request uses the same 16-token input from the
length experiment, a fresh KV cache and 32 greedy output IDs. Loading,
tokenization, warmup and memory sampling are outside the timer. RSS is the
individual worker's resident memory sampled after each request.

### Measured on the i9-13900H

Medians from eight requests per setting using SmolLM2-135M INT8 and ONNX
Runtime 1.22.1. Decode speedup divides each rate by the one-thread median.

| Threads | TTFT (ms) | Decode (tokens/s) | Decode speedup | RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 124.41 | 18.98 | 1.00× | 458.9 |
| 2 | 94.30 | 21.87 | 1.15× | 460.2 |
| 4 | 77.52 | 24.36 | 1.28× | 460.8 |
| 8 | 152.12 | 23.85 | 1.26× | 461.8 |

Going from four to eight threads nearly doubled median TTFT. Decode
rates overlapped substantially, with no clear benefit from eight threads.
Use four as the local baseline. All 32 requests produced identical token
IDs. The response before the first stop token failed to count to ten.
Fixed-length timing continued past that stop token.

[profile_decode.py](profile_decode.py) collects a separate four-thread
ONNX Runtime profile under `runs/`. It sums node durations for the final
31 decode steps, excluding warmup and prefill. The embedding weight
dequantization node ran 31 times and took 32.7% of summed kernel time in
one profile. This suggests testing whether reusing the converted weights
saves time at an acceptable memory cost. The profile alone cannot explain
why scaling flattened.

## Milestone 3, step 2 — Precompute the output projection weights

The model uses one quantized table in two places. The input lookup selects
rows for the current token IDs. The output layer scores the entire vocabulary
using the transposed table. In the original graph, each step converts that
whole table to FP32 before multiplying.

[cache_head.py](cache_head.py) computes the constant matrix once using
`(Q.T.astype(float32) - zero_point) * scale`. It keeps the quantized input
lookup and the per-request KV cache unchanged. The extra 576 × 49,152
FP32 values occupy 108 MiB. Both ONNX files stay in the ignored model
folder. The original remains the default for all earlier experiments.

After [CPU setup](FIRST_TRACE.md), run these commands from PowerShell.
Use the plotting environment from Milestone 2 for the final command.

```powershell
.\.venv\Scripts\python.exe -m pip install onnx==1.19.1 psutil==7.0.0
.\.venv\Scripts\python.exe cache_head.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe cache_benchmark.py
.\.venv\Scripts\python.exe profile_decode.py
.\.venv\Scripts\python.exe profile_decode.py --cached
$run = Get-ChildItem runs -Directory -Filter 'cache-*' | Sort-Object Name -Descending | Select-Object -First 1
python plot_results.py (Join-Path $run.FullName 'results.json')
```

[cache_benchmark.py](cache_benchmark.py) alternates which model runs first
in ten pairs. Each model gets its own four-thread process and two warmup
tokens. Each request uses the same 16-token input, an empty KV cache and
32 greedy output IDs. Build time, loading, warmup, tokenization, memory
sampling and profiling are outside the timer. The two profile commands
write separate ONNX Runtime traces under `runs/`.

### Measured on the i9-13900H

| Model | Median TTFT (ms) | Median decode (tokens/s) | Median end to end (tokens/s) | Median worker RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Original | 78.63 | 23.62 | 22.81 | 461.2 |
| Cached output weights | 47.83 | 37.28 | 35.20 | 541.7 |

The cached model decoded faster in 9 of 10 pairs. The ratio of the two
median rates was 1.58×. Computing a speedup within each pair first gave
a median of 1.62×. Resident memory after a request rose by 80.5 MiB.
All 20 outputs matched token for token. Both versions failed the counting
task, so this checks consistency on one input only.

In separate profiles, the full-table conversion ran 31 times during the
original's 31 decode steps and zero times with cached weights. The earlier
1 / (1 − 0.327) ≈ 1.49× estimate assumes all other work stays constant
and uses the share of summed profiled kernel time. The benchmark measures
elapsed time in separate, unprofiled requests. Its speedup can differ from
that estimate.
