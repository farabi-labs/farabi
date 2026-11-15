import pytest

from farabi.models.hf import SMOKE_MODEL, HFGenerator

MSG = [{"role": "user", "content": "Write one sentence about rivers."}]


def test_unknown_decoding_is_refused_before_loading():
    with pytest.raises(ValueError, match="greedy or sample"):
        HFGenerator(SMOKE_MODEL, "bf16", decoding="beam")


@pytest.mark.gpu
def test_greedy_ignores_the_seed_and_sampling_repeats_with_it():
    greedy = HFGenerator(SMOKE_MODEL, "bf16")
    assert greedy.name.endswith("@bf16")
    assert greedy.generate(MSG, None, 24, seed=0).text == greedy.generate(MSG, None, 24, seed=1).text
    del greedy
    sample = HFGenerator(SMOKE_MODEL, "bf16", decoding="sample")
    assert sample.name.endswith("@bf16+sample")
    a, b, c = (sample.generate(MSG, None, 24, seed=s).text for s in (0, 0, 1))
    assert a == b
    assert a != c
