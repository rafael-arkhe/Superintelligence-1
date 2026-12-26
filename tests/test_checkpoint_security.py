import ast
import os
import pickle
import sys
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import checkpoints  # noqa: E402
from config import Config  # noqa: E402
import export  # noqa: E402


class _MaliciousPayload:
    """Pickle gadget that creates a marker directory via os.mkdir if unsafely unpickled."""

    def __init__(self, marker_path: str) -> None:
        self.marker_path = marker_path

    def __reduce__(self):
        return (os.mkdir, (self.marker_path,))


def _import_train():
    """Import train module even in minimal environments without optional datasets package."""
    try:
        import train

        return train
    except ModuleNotFoundError as exc:
        if exc.name not in {"datasets", "huggingface_hub"}:
            raise
        stub_data = types.ModuleType("data")
        stub_data.build_eval_loader = None  # type: ignore[attr-defined]
        stub_data.build_loader = None  # type: ignore[attr-defined]
        stub_data.dropped_sources = None  # type: ignore[attr-defined]
        prev_data = sys.modules.get("data")
        sys.modules["data"] = stub_data
        try:
            import train

            return train
        finally:
            if prev_data is None:
                sys.modules.pop("data", None)
            else:
                sys.modules["data"] = prev_data


class _TinyDummyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tok_emb = torch.nn.Embedding(16, 8)
        self.lm_head = torch.nn.Linear(8, 16, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.mtp = None
        self.cfg = types.SimpleNamespace(tie_embeddings=True)


def test_load_payload_accepts_valid_checkpoint_and_raw_state_dict(tmp_path: Path) -> None:
    model = _TinyDummyModel()
    cfg = Config(vocab_size=16, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=16, max_seq_len=32)

    ckpt_path = tmp_path / "valid.pt"
    payload = checkpoints.build_payload(cfg, "pretrain", 42, model, complete=True, metrics={"loss": 1.25})
    checkpoints.save_payload(str(ckpt_path), payload)

    loaded = checkpoints.load_payload(str(ckpt_path), map_location="cpu")
    assert loaded["stage"] == "pretrain"
    assert loaded["step"] == 42
    assert loaded["complete"] is True
    assert torch.equal(loaded["model"]["tok_emb.weight"], model.tok_emb.weight)

    raw_path = tmp_path / "raw_state.pt"
    checkpoints.save_payload(str(raw_path), model.state_dict())
    loaded_raw = checkpoints.load_payload(str(raw_path), map_location="cpu")
    assert torch.equal(loaded_raw["tok_emb.weight"], model.tok_emb.weight)


def test_load_payload_rejects_invalid_structure(tmp_path: Path) -> None:
    non_dict_path = tmp_path / "non_dict.pt"
    torch.save([1, 2, 3], non_dict_path)
    with pytest.raises(ValueError, match="non-empty dict"):
        checkpoints.load_payload(str(non_dict_path), map_location="cpu")

    empty_dict_path = tmp_path / "empty.pt"
    torch.save({}, empty_dict_path)
    with pytest.raises(ValueError, match="non-empty dict"):
        checkpoints.load_payload(str(empty_dict_path), map_location="cpu")

    bad_model_path = tmp_path / "bad_model.pt"
    torch.save({"model": {"layer": "not-a-tensor"}}, bad_model_path)
    with pytest.raises(ValueError, match="str -> Tensor"):
        checkpoints.load_payload(str(bad_model_path), map_location="cpu")

    bad_config_path = tmp_path / "bad_config.pt"
    torch.save({"model": {"w": torch.zeros(2)}, "config": "not-a-dict"}, bad_config_path)
    with pytest.raises(ValueError, match="payload\\['config'\\]"):
        checkpoints.load_payload(str(bad_config_path), map_location="cpu")


def test_malicious_pickle_checkpoint_rejected_fail_closed(tmp_path: Path) -> None:
    marker_payload = tmp_path / "pwned_load_payload"
    ckpt_payload = tmp_path / "malicious_payload.pt"
    torch.save({"model": _MaliciousPayload(str(marker_payload))}, ckpt_payload)

    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        checkpoints.load_payload(str(ckpt_payload), map_location="cpu")
    assert not marker_payload.exists(), "load_payload executed malicious __reduce__ gadget!"

    train = _import_train()
    marker_train = tmp_path / "pwned_train_loader"
    ckpt_train = tmp_path / "malicious_train.pt"
    torch.save({"model": _MaliciousPayload(str(marker_train))}, ckpt_train)

    dummy_model = _TinyDummyModel()
    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        train.load_model_checkpoint(str(ckpt_train), dummy_model, torch.device("cpu"))
    assert not marker_train.exists(), "train.load_model_checkpoint executed malicious __reduce__ gadget!"

    marker_export = tmp_path / "pwned_export"
    ckpt_export = tmp_path / "malicious_export.pt"
    torch.save({"model": _MaliciousPayload(str(marker_export))}, ckpt_export)

    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        export.export_checkpoint(str(ckpt_export), str(tmp_path / "out_malicious"), save_tokenizer=False)
    assert not marker_export.exists(), "export.export_checkpoint executed malicious __reduce__ gadget!"


def test_export_checkpoint_fails_closed_without_safetensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _TinyDummyModel()
    cfg = Config(vocab_size=16, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=16, max_seq_len=32)
    ckpt_path = tmp_path / "clean.pt"
    checkpoints.save_payload(str(ckpt_path), checkpoints.build_payload(cfg, "pretrain", 1, model))

    out_dir = tmp_path / "exported_no_safetensors"
    monkeypatch.setitem(sys.modules, "safetensors", None)
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)

    with pytest.raises(RuntimeError, match="safetensors"):
        export.export_checkpoint(str(ckpt_path), str(out_dir), save_tokenizer=False)

    assert not (out_dir / "pytorch_model.bin").exists(), "Insecure pytorch_model.bin fallback file was written!"


def test_export_checkpoint_writes_safetensors(tmp_path: Path) -> None:
    pytest.importorskip("safetensors.torch")
    model = _TinyDummyModel()
    cfg = Config(vocab_size=16, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=16, max_seq_len=32)
    ckpt_path = tmp_path / "clean.pt"
    checkpoints.save_payload(str(ckpt_path), checkpoints.build_payload(cfg, "pretrain", 1, model))

    out_dir = tmp_path / "exported_ok"
    export.export_checkpoint(str(ckpt_path), str(out_dir), save_tokenizer=False)

    assert (out_dir / "model.safetensors").exists()
    assert not (out_dir / "pytorch_model.bin").exists()


def _is_torch_attr_call(node: ast.Call, attr_name: str) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == attr_name
        and isinstance(func.value, ast.Name)
        and func.value.id == "torch"
    )


def test_no_weights_only_false_in_repo_ast() -> None:
    py_files = sorted(
        p for p in REPO_ROOT.rglob("*.py")
        if "tests" not in p.relative_to(REPO_ROOT).parts
        and ".git" not in p.parts
    )
    assert py_files, "Expected Python source files in repository"

    violations: list[str] = []
    checkpoints_torch_load_calls = 0

    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        violations.append(f"{rel}:{node.lineno}: forbidden weights_only=False")

                if _is_torch_attr_call(node, "load"):
                    if rel != "checkpoints.py":
                        violations.append(
                            f"{rel}:{node.lineno}: direct torch.load() forbidden outside checkpoints.py"
                        )
                    else:
                        checkpoints_torch_load_calls += 1
                        has_weights_only_true = any(
                            kw.arg == "weights_only"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                            for kw in node.keywords
                        )
                        if not has_weights_only_true:
                            violations.append(
                                f"{rel}:{node.lineno}: checkpoints.py torch.load() must pass weights_only=True"
                            )

                if rel == "export.py" and _is_torch_attr_call(node, "save"):
                    violations.append(f"{rel}:{node.lineno}: insecure torch.save() fallback forbidden in export.py")

            if rel == "export.py" and isinstance(node, ast.Constant) and node.value == "pytorch_model.bin":
                violations.append(f"{rel}:{node.lineno}: pytorch_model.bin fallback forbidden in export.py")

    assert checkpoints_torch_load_calls == 1, (
        f"Expected exactly 1 canonical torch.load(..., weights_only=True) in checkpoints.py, "
        f"found {checkpoints_torch_load_calls}"
    )
    assert not violations, "Checkpoint security AST violations found:\n" + "\n".join(violations)
