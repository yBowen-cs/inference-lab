"""Profile CPU operator time separately from the thread scaling measurements."""
import argparse
import json
from collections import Counter
from pathlib import Path

from benchmark import OUTPUT_TOKENS, build_prompts


def decode_kernel_us(events, decode_steps):
    """Group kernel durations by node for the last steps of a sequential session."""
    runs = sorted(e["ts"] for e in events if e["name"] == "model_run")
    if decode_steps < 1 or len(runs) < decode_steps + 1:
        raise ValueError("Need one prefill and the requested decode steps.")
    start = runs[-decode_steps]
    durations = Counter()
    for event in events:
        if event["name"].endswith("_kernel_time") and event["ts"] >= start:
            durations[event["name"].removesuffix("_kernel_time")] += event["dur"]
    if not durations.total():
        raise ValueError("The profile contains no timed decode operators.")
    return durations


def main():
    import first_trace as cpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true", help="Profile the precomputed head.")
    args = parser.parse_args()
    weights = cpu.CACHED_WEIGHTS if args.cached else cpu.WEIGHTS
    folder = Path(__file__).parent / "runs"
    folder.mkdir(exist_ok=True)
    prefix = "decode_cached" if args.cached else "decode"
    session, tokenizer = cpu.load_backend(weights=weights, profile_prefix=folder / prefix)
    ids = build_prompts(lambda text: cpu.encode_prompt(tokenizer, text))[16]
    for count in (2, OUTPUT_TOKENS):
        step, _ = cpu.new_request(session, ids)
        for _ in range(count):
            step()
    path = Path(session.end_profiling())
    events = json.loads(path.read_text(encoding="utf-8"))
    durations = decode_kernel_us(events, OUTPUT_TOKENS - 1)
    print(f"Top nodes by summed decode kernel time ({weights}, {cpu.THREADS} threads)")
    for node, duration in durations.most_common(5):
        print(f"{duration / durations.total():6.1%}  {node}")
    print("Saved", path)


if __name__ == "__main__":
    main()
