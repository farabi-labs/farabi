import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from farabi.adapters import build_llama_like_spec, load_graph_package
from farabi.adapters.export import export_graph_package
from farabi.cli import main
from farabi.core.graph import build_model, load_graph_spec, save_graph_spec
from farabi.plugins import register_builtin_plugins
from farabi.profiles import load_profile


@pytest.fixture
def package(tmp_path):
    register_builtin_plugins()
    config = dict(model_type="qwen2", hidden_size=16, intermediate_size=32,
                  num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                  vocab_size=64, tie_word_embeddings=True)
    spec = build_llama_like_spec(config, graph_id="tiny", target_profile="8gb-laptop",
                                precision="fp32", placement="cpu", license="apache-2.0",
                                source_weights={"donor_id": "tiny"})
    src = tmp_path / "source"
    src.mkdir()
    save_graph_spec(spec, src / "graph.yaml")
    weights = build_model(spec).state_dict()
    del weights["readouts.lm_head.weight"]
    save_file(weights, src / "model.safetensors")
    (src / "provenance.json").write_text(json.dumps({"git_sha": "original", "parity_passed": False,
                                                      "precision": "fp32", "placement": "cpu"}))
    (src / "tokenizer.json").write_text("{}")
    return src


def test_retarget_and_cast(package, tmp_path):
    profile = load_profile(Path("profiles/16gb-consumer.yaml"))
    out = export_graph_package(package, out_dir=tmp_path / "out", target_profile=profile,
                               precision="bf16", placement="cpu")
    spec = load_graph_spec(out / "graph.yaml")
    assert spec.target_profile == profile.id
    assert spec.source_weights == {"donor_id": "tiny"}
    assert (out / "tokenizer.json").read_text() == "{}"
    assert (out / "card_summary.md").is_file()
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["precision"] == "bf16"
    assert provenance["source_provenance"]["precision"] == "fp32"
    assert provenance["parity_passed"] is False
    assert provenance["source_provenance"]["git_sha"] == "original"
    weights = load_file(out / "model.safetensors")
    assert all(w.dtype == torch.bfloat16 for w in weights.values())
    assert "readouts.lm_head.weight" not in weights
    model = load_graph_package(out, profile=profile)
    assert model.encoder.embed.weight is model.readouts["lm_head"].weight


def test_reject_invalid_package_or_budget(package, tmp_path):
    profile = load_profile(Path("profiles/16gb-consumer.yaml"))
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        export_graph_package(package, out_dir=out, target_profile=replace(profile, vram_budget_mib=1))
    assert not out.exists()
    save_file({}, package / "model.safetensors")
    with pytest.raises(ValueError, match="missing required keys"):
        export_graph_package(package, out_dir=out, target_profile=profile)
    assert not out.exists()


def test_cli_export_end_to_end(package, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["export", "--package", str(package), "--profile", "profiles/80gb-h100.yaml",
                 "--placement", "cuda", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["target_profile"] == "80gb-h100"
    assert load_graph_spec(out / "graph.yaml").encoder.placement == "cuda"
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["placement"] == "cuda"
    assert provenance["source_provenance"]["placement"] == "cpu"


def test_source_parity_and_no_overwrite(package, tmp_path):
    profile = load_profile(Path("profiles/16gb-consumer.yaml"))
    out = tmp_path / "out"
    (package / "provenance.json").unlink()
    export_graph_package(package, out_dir=out, target_profile=profile)
    assert json.loads((out / "provenance.json").read_text()).get("parity_passed") is None
    with pytest.raises(FileExistsError):
        export_graph_package(package, out_dir=out, target_profile=profile)
    with pytest.raises(ValueError, match="overlap"):
        export_graph_package(package, out_dir=package / "nested", target_profile=profile)
    (package / "provenance.json").write_text('{"parity_passed":true}')
    cast = export_graph_package(package, out_dir=tmp_path / "cast", target_profile=profile,
                                precision="bf16")
    prov = json.loads((cast / "provenance.json").read_text())
    assert prov["source_provenance"]["parity_passed"] is True
    assert prov["parity_passed"] is None


def test_offline_agent_cli(tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from farabi.eval.types import GenResult
    from farabi.gpu import queue
    from farabi.models import hf

    model_loader = Mock()
    tokenizer_loader = Mock()
    tokenizer_loader.return_value.chat_template = ""
    monkeypatch.setattr(hf.AutoTokenizer, "from_pretrained", tokenizer_loader)
    monkeypatch.setattr(hf.AutoModelForCausalLM, "from_pretrained", model_loader)
    monkeypatch.setattr(queue, "gpu_slot", lambda job: nullcontext())
    monkeypatch.setattr(hf, "gpu_slot", lambda job: nullcontext())
    monkeypatch.setattr(hf.HFGenerator, "generate", lambda *args: GenResult("done", [], False, 1, 0.1))
    events = tmp_path / "events.jsonl"
    assert main(["agent", "run", "--model", "fixture", "--precision", "bf16",
                 "--prompt", "say done", "--events", str(events), "--local-files-only"]) == 0
    assert json.loads(capsys.readouterr().out)["final_answer"] == "done"
    assert len(events.read_text().splitlines()) == 3
    for loader in (model_loader, tokenizer_loader):
        assert loader.call_args.kwargs["local_files_only"] is True
    assert model_loader.call_args.kwargs["use_kernels"] is False


def test_cpu_package_agent_vram(package, monkeypatch, capsys):
    from contextlib import nullcontext

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from farabi.agent.graph_gen import GraphGenerator
    from farabi.eval.types import GenResult
    from farabi.gpu import queue

    Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")).save(str(package / "tokenizer.json"))
    monkeypatch.setattr(queue, "gpu_slot", lambda job: nullcontext())
    monkeypatch.setattr(GraphGenerator, "generate", lambda *args: GenResult("done", [], False, 1, 0.1))
    assert main(["agent", "run", "--package", str(package), "--prompt", "say done"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["idle_context_source"] == "cpu-only"
    assert payload["total_estimated_mib"] == payload["idle_context_mib"] == 0


def test_cast_removes_active_verification(package, tmp_path):
    (package / "provenance.json").write_text('{"parity_passed":true,"parity":{"passed":true}}')
    out = export_graph_package(package, out_dir=tmp_path / "out", precision="bf16",
                               target_profile=load_profile(Path("profiles/16gb-consumer.yaml")))
    record = json.loads((out / "provenance.json").read_text())
    assert "parity" not in record
    assert record["source_provenance"]["parity"]["passed"]


@pytest.mark.parametrize("check", ["profile", "template"])
def test_package_runtime_contract(package, tmp_path, monkeypatch, check):
    from contextlib import nullcontext
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from farabi.agent import GraphGenerator
    from farabi.eval.types import GenResult
    from farabi.gpu import queue

    Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")).save(str(package / "tokenizer.json"))
    (package / "chat_template.jinja").write_text("CUSTOM <function= {{ messages[-1].content }} {{ tools[0].function.name }}")
    profile = load_profile(Path("profiles/16gb-consumer.yaml"))
    out = export_graph_package(package, out_dir=tmp_path / "out", target_profile=profile)
    monkeypatch.setattr(queue, "gpu_slot", lambda job: nullcontext())

    def generate(self, messages, tools, *args):
        if check == "profile":
            assert self.max_seq_len == profile.target_context
        else:
            assert self.format_prompt(messages, tools).startswith("CUSTOM <function= hello ")
            calls, bad = self._parser("<tool_call><function=list_files></function></tool_call>", tools)
            assert not bad and calls[0].name == "list_files"
        return GenResult("done", [], False, 1, 0.1)

    monkeypatch.setattr(GraphGenerator, "generate", generate)
    assert main(["agent", "run", "--package", str(out), "--prompt", "hello"]) == 0
