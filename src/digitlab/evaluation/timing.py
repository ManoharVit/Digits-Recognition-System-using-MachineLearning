"""Measure warm inference on prepared, fixed validation inputs."""

from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from digitlab.contracts import Int64Array


def measure_inference(
    predict: Callable[[NDArray[Any]], Int64Array],
    queries: NDArray[Any],
    calls: int = 200,
    repetitions: int = 5,
) -> dict[str, Any]:
    if calls <= 0 or repetitions <= 0 or len(queries) < calls:
        raise ValueError("Insufficient benchmark queries")
    for i in range(20):
        start = i % calls
        predict(queries[start : start + 1])
    timings = []
    for _ in range(repetitions):
        for i in range(calls):
            start_time = perf_counter()
            predict(queries[i : i + 1])
            timings.append((perf_counter() - start_time) * 1000)
    batch_times = []
    for _ in range(repetitions):
        start_time = perf_counter()
        predict(queries[:calls])
        batch_times.append(perf_counter() - start_time)
    return {
        "warmup_calls": 20,
        "single_calls": calls * repetitions,
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "batch_size": calls,
        "batch_repetitions": repetitions,
        "batch_throughput_per_second": calls / float(np.median(batch_times)),
        "single_latency_ms": timings,
        "batch_seconds": batch_times,
    }
