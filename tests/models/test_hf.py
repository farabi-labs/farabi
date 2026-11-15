import pytest

from farabi.eval.types import ModelLoadError
from farabi.models.hf import SMOKE_MODEL, HFGenerator


@pytest.mark.gpu
def test_hf_generator_generates_and_reports_tokens():
    g = HFGenerator(SMOKE_MODEL, precision="bf16")
    r = g.generate([{"role": "user", "content": "Say hi."}], None, 8, seed=0)
    assert 0 < r.n_tokens <= 8 and r.seconds > 0
    assert g.name == f"{SMOKE_MODEL}@bf16"


@pytest.mark.gpu
def test_hf_generator_missing_model_raises_model_load_error():
    with pytest.raises(ModelLoadError) as err:
        HFGenerator("farabi-lab/no-such-model-xyz", precision="bf16")
    assert "no-such-model-xyz" in str(err.value)
