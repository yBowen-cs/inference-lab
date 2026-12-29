"""Measure output token arrivals for one inference request."""
from collections.abc import Callable
from time import perf_counter_ns


def record(next_token: Callable[[], int], count: int) -> list[float]:
    """Return cumulative milliseconds from request start to each token.

    The prompt is already tokenized. Each call to next_token() runs the
    model synchronously and returns one generated token ID.
    """
    arrivals_ms = []
    start_ns = perf_counter_ns()
    for _ in range(count):
        next_token()
        elapsed_ns = perf_counter_ns() - start_ns
        arrivals_ms.append(elapsed_ns / 1_000_000)
    return arrivals_ms
