import pytest
import torch

from farabi.micro.blocks import BLOCKS, MicroLM, count_params

VOCAB = 50


def small_lm(**overrides) -> MicroLM:
    kwargs = dict(vocab=VOCAB, d_model=32, n_layers=2, n_heads=4, block="baseline")
    kwargs.update(overrides)
    return MicroLM(**kwargs)


def test_baseline_block_is_registered():
    assert "baseline" in BLOCKS
    block = BLOCKS["baseline"](d_model=32, n_heads=4)
    assert isinstance(block, torch.nn.Module)


def test_unknown_block_raises_key_error_naming_available_blocks():
    with pytest.raises(KeyError, match="baseline"):
        small_lm(block="no-such-block")


def test_forward_shape():
    torch.manual_seed(0)
    tokens = torch.randint(0, VOCAB, (2, 16))
    assert small_lm()(tokens).shape == (2, 16, VOCAB)


def test_causal_mask_blocks_the_future():
    torch.manual_seed(0)
    model = small_lm().eval()
    tokens = torch.randint(0, VOCAB, (1, 16))
    changed = tokens.clone()
    t = 7
    changed[0, t + 1] = (tokens[0, t + 1] + 1) % VOCAB
    with torch.no_grad():
        a, b = model(tokens), model(changed)
    assert torch.equal(a[0, : t + 1], b[0, : t + 1])
    assert not torch.allclose(a[0, t + 1], b[0, t + 1])


def test_loops_do_not_add_parameters():
    assert count_params(small_lm(loops=1)) == count_params(small_lm(loops=3))
