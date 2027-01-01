"""Compare runtime dequantization against a precomputed output matrix."""
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from benchmark import OUTPUT_TOKENS
from thread_scaling import measure_blocks


ORDERS = [("original", "cached"), ("cached", "original")] * 5


def summarize_cache(traces):
    rows = []
    for variant in ("original", "cached"):
        group = [t for t in traces if t["variant"] == variant]
        rows.append({
            "variant": variant, "requests": len(group),
            "rss_mib": median(t["rss_mib"] for t in group),
            **{k: median(t["metrics"][k] for t in group) for k in group[0]["metrics"]},
        })
    return rows


def compare_pairs(traces):
    pairs = {}
    for t in traces:
        pair = pairs.setdefault(t["block"], {})
        if t["variant"] in pair:
            raise ValueError("Duplicate request in a pair.")
        pair[t["variant"]] = t
    comparisons = []
    for block, pair in sorted(pairs.items()):
        if set(pair) != {"original", "cached"}:
            raise ValueError("Each pair needs both models.")
        original, cached = pair["original"], pair["cached"]
        comparisons.append({
            "block": block,
            "same_output": original["output_ids"] == cached["output_ids"],
            "decode_speedup": (cached["metrics"]["decode_tokens_per_s"]
                               / original["metrics"]["decode_tokens_per_s"]),
        })
    return comparisons


def main():
    import first_trace as cpu
    import psutil

    if not (cpu.FOLDER / cpu.CACHED_WEIGHTS).is_file():
        raise SystemExit("Run cache_head.py first to build the cached model.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = Path(__file__).parent / "runs" / f"cache-{stamp}"
    folder.mkdir(parents=True)
    configurations = {
        "original": {"threads": cpu.THREADS, "weights": cpu.WEIGHTS},
        "cached": {"threads": cpu.THREADS, "weights": cpu.CACHED_WEIGHTS},
    }
    sessions, traces = measure_blocks("variant", configurations, ORDERS)
    for label, session in zip(configurations, sessions, strict=True):
        session["variant"] = label
        session["file_bytes"] = (cpu.FOLDER / session["weights"]).stat().st_size
    pairs = compare_pairs(traces)
    results = {
        "sessions": sessions, "psutil": psutil.__version__,
        "output_tokens": OUTPUT_TOKENS, "warmup_tokens_per_session": 2,
        "traces": traces, "medians": summarize_cache(traces), "pairs": pairs,
    }
    path = folder / "results.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for row in results["medians"]:
        print(f"{row['variant']} | TTFT {row['ttft_ms']:.2f} ms | "
              f"decode {row['decode_tokens_per_s']:.2f} tokens/s | RSS {row['rss_mib']:.1f} MiB")
    print(f"Median paired decode speedup: {median(p['decode_speedup'] for p in pairs):.2f}x")
    print(f"Identical output IDs: {sum(p['same_output'] for p in pairs)}/{len(pairs)} pairs")
    print("Saved", path)


if __name__ == "__main__":
    main()
