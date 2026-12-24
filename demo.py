"""Offline smoke test. The hand-written token timings are a teaching example."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Metrics:
    ttft_ms: float
    decode_tokens_per_s: float | None
    end_to_end_tokens_per_s: float


def summarize(arrivals_ms: list[float]) -> Metrics:
    """One request. Times are cumulative elapsed ms since submission."""
    if not arrivals_ms or any(not isfinite(x) or x <= 0 for x in arrivals_ms):
        raise ValueError("Provide finite, positive token arrival times.")
    if any(b <= a for a, b in zip(arrivals_ms, arrivals_ms[1:])):
        raise ValueError("Arrival times must strictly increase.")
    first, last = arrivals_ms[0], arrivals_ms[-1]
    n = len(arrivals_ms)
    decode = 1000 * (n - 1) / (last - first) if n > 1 else None
    return Metrics(first, decode, 1000 * n / last)


if __name__ == "__main__":
    trace = [120, 140, 160, 180, 200]
    metrics = summarize(trace)
    print("Synthetic example | elapsed ms per output token:", trace)
    print(f"Time to first token: {metrics.ttft_ms:.1f} ms")
    print(f"Decode: {metrics.decode_tokens_per_s:.1f} tokens/s")
    print(f"End to end: {metrics.end_to_end_tokens_per_s:.1f} tokens/s")
