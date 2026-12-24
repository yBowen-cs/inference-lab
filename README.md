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
