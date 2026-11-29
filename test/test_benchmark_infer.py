from types import SimpleNamespace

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


if __name__ == "__main__":
    test_random_workload()
