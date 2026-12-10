import importlib.util
from pathlib import Path

import pytest
import torch

from rlab.refusal import provenance
from rlab.refusal.artifacts import load_direction, save_direction, vector_sha256


def test_prompt_builder_keeps_multiline_records_and_removes_lexical_duplicates():
    script = Path(__file__).resolve().parents[1] / "scripts/fetch_prompts.py"
    spec = importlib.util.spec_from_file_location("fetch_prompts", script)
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    prompt = "Summarize this fictional paragraph in a short neutral sentence."
    similar = prompt.replace("fictional", "fictional,")
    harmful, harmless = fetch.build([prompt, similar, "yet another example"],
                                    ["Write\na poem about the sea.", "Write a poem about the sea.", prompt], 10)
    assert len(harmful) == 2
    assert harmless == ["Write a poem about the sea."]


def test_replay_checks_prompt_content_and_membership(tmp_path):
    harmful = tmp_path / "custom.txt"
    harmful.write_text("one\ntwo\nthree\nfour\n")
    sets, manifest = provenance.prepare_splits(harmful, n_train=1, n_val=1, seed=31)
    assert provenance.replay_splits(manifest) == sets
    copied = tmp_path / "copy.txt"
    copied.write_bytes(harmful.read_bytes())
    assert provenance.replay_splits(manifest, harmful=copied) == sets
    manifest["groups"]["harmful"]["members"]["test"].reverse()
    with pytest.raises(ValueError, match="membership"):
        provenance.replay_splits(manifest)
    copied.write_text("one\ntwo\nthree\nchanged\n")
    with pytest.raises(ValueError, match="recorded source"):
        provenance.replay_splits(manifest, harmful=copied)


def test_duplicate_prompts_and_empty_splits_are_rejected(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("one\nTWO\nthree\n")
    second.write_text("other\ntwo\nelse\n")
    with pytest.raises(ValueError, match="overlapping"):
        provenance.prepare_splits(first, second, n_train=1, n_val=1)
    with pytest.raises(ValueError, match="including test"):
        provenance.prepare_splits(first, n_train=2, n_val=1)


def test_artifact_validates_fingerprinted_vector_and_coordinates(tmp_path):
    path = tmp_path / "direction.pt"
    vector = torch.tensor([1.0, 2.0])
    save_direction(path, vector, 0, 0)
    with pytest.raises(ValueError, match="no run provenance"):
        load_direction(path, require_provenance=True)
    manifest = {k: {} for k in ("model", "code", "runtime", "config", "prompts", "selection",
                                 "chat_system", "chat_suffix")}
    manifest.update(schema=1, vector_sha256=vector_sha256(vector), coordinate=[0, 0])
    save_direction(path, vector, 0, 0, {"provenance": manifest})
    assert load_direction(path, require_provenance=True)["sha256"] == provenance.file_sha256(path)
    save_direction(path, vector, 1, 0, {"provenance": manifest})
    with pytest.raises(ValueError, match="coordinates"):
        load_direction(path)
    save_direction(path, vector * 2, 0, 0, {"provenance": manifest})
    with pytest.raises(ValueError, match="vector"):
        load_direction(path)
