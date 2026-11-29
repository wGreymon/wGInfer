from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

if __package__:
    from . import benchmark_infer as bench
else:
    import benchmark_infer as bench


def test_random_workload():
    tokenizer = SimpleNamespace(
        all_special_ids=[0, 3], added_tokens_decoder={4: SimpleNamespace(special=True)},
        get_vocab=lambda: {"a": 5, "pad": 0, "b": 2, "eos": 3, "control": 4, "added": 9},
    )
    warm, first, second = bench.random_inputs(tokenizer, 7, 64, 1, 2, 42)
    assert [first, second] == bench.random_inputs(tokenizer, 7, 64, 0, 2, 42)
    assert first != second and warm != first
    assert len(first) == 64 and set(first) == {2, 5}
    assert first != bench.random_inputs(tokenizer, 7, 64, 0, 1, 51)[0]
    assert bench.output_lengths("1, 4,") == [1, 4]


def test_streamer_ignores_prompt():
    streamer = bench.TokenTimingStreamer()
    with patch.object(bench.time, "perf_counter", side_effect=[10, 11]):
        streamer.put(torch.tensor([[9]]))
        streamer.put(torch.tensor([3]))
        streamer.put(torch.tensor([4]))
        streamer.end()
    assert streamer.token_times == [10, 11]


def test_metrics():
    # Token 0 is EOS. It counts as generated, and disappears when decoding to text.
    tokenizer = SimpleNamespace(
        decode=lambda ids, skip_special_tokens: " ".join(str(i) for i in ids if i),
        encode=lambda text, add_special_tokens: text.split(),
    )
    requests = [
        bench.RequestTiming(10, 14, [11, 12, 13.5], [12, 13, 0]),
        bench.RequestTiming(16, 18, [16.5], [0]),
    ]
    row = bench.summarize(requests, 8, tokenizer)
    assert row["duration_s"] == 8 and row["total_output_tokens"] == 4
    assert row["retokenized_output_tokens"] == 2 and row["concurrency"] == 0.75
    assert row["peak_output_tokens_per_sec"] == 1 and row["peak_concurrent_requests"] == 1
    assert row["requests_per_sec"] == 0.25 and row["tokens_per_sec"] == 0.5
    assert row["input_tokens_per_sec"] == 2 and row["total_tokens_per_sec"] == 2.5
    expected = {
        # Each tuple is (sample count, mean, P50, P90, P95, P99, maximum).
        "e2el_ms": (2, 3000, 3000, 3800, 3900, 3980, 4000),
        "ttft_ms": (2, 750, 750, 950, 975, 995, 1000),
        "tpot_ms": (1, 1500, 1500, 1500, 1500, 1500, 1500),
        "itl_ms": (2, 1250, 1250, 1450, 1475, 1495, 1500),
        "output_tok_s_per_request": (2, 0.625, 0.625, 0.725, 0.7375, 0.7475, 0.75),
    }
    for metric, values in expected.items():
        stats = row["metrics"][metric]
        np.testing.assert_allclose([stats[key] for key in ("count", "mean", "p50", "p90", "p95", "p99", "max")], values)

    metrics = bench.summarize(requests[1:], 8, tokenizer)["metrics"]
    for metric in ("tpot_ms", "itl_ms"):
        assert metrics[metric]["count"] == 0 and metrics[metric]["p99"] is None

    chunked = bench.RequestTiming(1, 5, [2, 2, 4, 4], [1, 2, 3, 4])
    intervals = bench.summarize([chunked], 8, tokenizer)["metrics"]["itl_ms"]
    assert intervals["count"] == 2 and intervals["mean"] == intervals["p99"] == 1000


def test_serving_report():
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens: "x", encode=lambda text, add_special_tokens: [1])
    request = bench.RequestTiming(0, 1, [0.25], [1])
    with redirect_stdout(StringIO()) as output:
        bench.print_serving_result("wginfer", bench.summarize([request], 8, tokenizer))

    lines = output.getvalue().strip().splitlines()
    assert [line for line in lines if ":" not in line] == [
        "============ Serving Benchmark Result ============",
        "----------------End-to-End Latency----------------",
        "---------------Time to First Token----------------",
        "-----Time per Output Token (excl. 1st token)------",
        "---------------Inter-Token Latency----------------",
        "=" * 50,
    ]
    fields = dict(line.split(":", 1) for line in lines if ":" in line)
    assert len(fields) == 37
    assert fields["Output token throughput (tok/s)"].strip() == "1.00"
    assert fields["Total generated tokens (retokenized)"].strip() == "1"
    for metric, value in (("E2E Latency", "1000.00"), ("TTFT", "250.00"), ("TPOT", "0.00"), ("ITL", "0.00")):
        for stat in ("Mean", "Median", "P90", "P95", "P99"):
            assert fields[f"{stat} {metric} (ms)"].strip() == value
    assert fields["Max ITL (ms)"].strip() == "0.00"


if __name__ == "__main__":
    test_random_workload()
    test_streamer_ignores_prompt()
    test_metrics()
    test_serving_report()
