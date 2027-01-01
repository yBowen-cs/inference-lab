"""Measure the effect of prompt length on one local CPU backend."""
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median


LENGTHS = (16, 512)
OUTPUT_TOKENS = 32
REPETITIONS = 10


def build_prompts(encode):
    # This sentence adds eight tokens with the pinned SmolLM2 tokenizer.
    context = "Data moves from memory to the CPU. "
    question = "Please count from one to ten."
    prompts = {16: encode(question), 512: encode(context * 62 + question)}
    for expected, ids in prompts.items():
        if len(ids) != expected:
            raise ValueError(f"Expected {expected} input tokens, got {len(ids)}.")
    return prompts


def run_order():
    """Balance which length runs first in each pair to limit timing drift."""
    for pair in range(1, REPETITIONS + 1):
        for length in LENGTHS if pair % 2 else reversed(LENGTHS):
            yield pair, length


def medians(traces):
    rows = []
    for length in LENGTHS:
        group = [t["metrics"] for t in traces if t["prompt_tokens"] == length]
        rows.append({
            "prompt_tokens": length,
            **{key: median(m[key] for m in group) for key in group[0]},
        })
    return rows


def main():
    # Keep test discovery and the offline demo free of model dependencies.
    import first_trace as cpu

    session, tokenizer = cpu.load_backend()
    prompts = build_prompts(lambda text: cpu.encode_prompt(tokenizer, text))
    print("Warming up both prompt lengths...", flush=True)
    for ids in prompts.values():
        step, _ = cpu.new_request(session, ids)
        step()
        step()
    del step

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = Path(__file__).parent / "runs" / f"lengths-{stamp}"
    folder.mkdir(parents=True)
    traces = []
    for pair, length in run_order():
        trace = cpu.measure_request(session, prompts[length], OUTPUT_TOKENS)
        traces.append({"pair": pair, **trace})
        metrics = trace["metrics"]
        print(f"Pair {pair:2}/{REPETITIONS} | {length:3} input tokens | "
              f"TTFT {metrics['ttft_ms']:7.2f} ms | "
              f"decode {metrics['decode_tokens_per_s']:.2f} tokens/s", flush=True)

    results = {
        **cpu.settings(), "warmup_tokens_per_length": 2,
        "output_tokens": OUTPUT_TOKENS, "repetitions_per_length": REPETITIONS,
        "traces": traces, "medians": medians(traces),
    }
    path = folder / "results.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Medians per input length")
    for row in results["medians"]:
        print(f"{row['prompt_tokens']:3} input tokens | TTFT {row['ttft_ms']:.2f} ms | "
              f"decode {row['decode_tokens_per_s']:.2f} tokens/s | "
              f"end to end {row['end_to_end_tokens_per_s']:.2f} tokens/s")
    print("Saved", path)


if __name__ == "__main__":
    main()
