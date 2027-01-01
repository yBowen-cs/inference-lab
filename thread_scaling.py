"""Measure one CPU request at a time, varying ONNX Runtime intra-op threads."""
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from benchmark import OUTPUT_TOKENS, build_prompts


THREADS = (1, 2, 4, 8)
# Each thread count runs in each position once and follows every other count once.
ORDERS = [(1, 2, 8, 4), (2, 4, 1, 8), (4, 8, 2, 1), (8, 1, 4, 2)] * 2


def prepare_worker(threads, weights=None):
    """Each worker owns one model. Only its session persists across requests."""
    import first_trace as cpu

    global session, prompt_ids
    weights = weights or cpu.WEIGHTS
    session, tokenizer = cpu.load_backend(threads, weights=weights)
    prompt_ids = build_prompts(lambda text: cpu.encode_prompt(tokenizer, text))[16]
    step, _ = cpu.new_request(session, prompt_ids)
    step()
    step()
    actual = session.get_session_options().intra_op_num_threads
    if actual != threads:
        raise RuntimeError(f"Requested {threads} threads, session reports {actual}.")
    return cpu.settings(actual, weights=weights)


def measure_worker():
    import first_trace as cpu
    import psutil

    trace = cpu.measure_request(session, prompt_ids, OUTPUT_TOKENS)
    trace["rss_mib"] = psutil.Process().memory_info().rss / 2**20
    return trace


def summarize_threads(traces):
    reference = next(t["output_ids"] for t in traces if t["threads"] == 4)
    rows = []
    for threads in THREADS:
        group = [t for t in traces if t["threads"] == threads]
        rows.append({
            "threads": threads,
            "requests": len(group),
            "matching_outputs": sum(t["output_ids"] == reference for t in group),
            "rss_mib": median(t["rss_mib"] for t in group),
            **{key: median(t["metrics"][key] for t in group) for key in group[0]["metrics"]},
        })
    for row in rows:
        row["decode_speedup"] = row["decode_tokens_per_s"] / rows[0]["decode_tokens_per_s"]
    return rows


def measure_blocks(group, configurations, orders):
    """Keep one process per setting, with exactly one active request at a time."""
    settings = []
    traces = []
    with ExitStack() as stack:
        workers = {}
        for label, options in configurations.items():
            print(f"Loading and warming up {group}={label}", flush=True)
            workers[label] = stack.enter_context(ProcessPoolExecutor(max_workers=1))
            settings.append(workers[label].submit(prepare_worker, **options).result())

        for block, order in enumerate(orders, 1):
            for label in order:
                # Wait before submitting the next request to avoid concurrent inference.
                trace = workers[label].submit(measure_worker).result()
                traces.append({"block": block, group: label, **trace})
                m = trace["metrics"]
                print(f"Round {block}/{len(orders)} | {group}={label} | "
                      f"TTFT {m['ttft_ms']:.2f} ms | "
                      f"decode {m['decode_tokens_per_s']:.2f} tokens/s", flush=True)
    return settings, traces


def main():
    import psutil

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = Path(__file__).parent / "runs" / f"threads-{stamp}"
    folder.mkdir(parents=True)
    print("Saving to", folder, flush=True)
    settings, traces = measure_blocks("threads", {n: {"threads": n} for n in THREADS}, ORDERS)
    results = {
        "sessions": settings, "psutil": psutil.__version__,
        "output_tokens": OUTPUT_TOKENS, "warmup_tokens_per_session": 2,
        "traces": traces, "medians": summarize_threads(traces),
    }
    path = folder / "results.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for row in results["medians"]:
        print(f"{row['threads']} thread(s) | {row['decode_tokens_per_s']:.2f} tokens/s | "
              f"{row['decode_speedup']:.2f}x | RSS {row['rss_mib']:.1f} MiB | "
              f"matching outputs {row['matching_outputs']}/{row['requests']}")
    print("Saved", path)


if __name__ == "__main__":
    main()
