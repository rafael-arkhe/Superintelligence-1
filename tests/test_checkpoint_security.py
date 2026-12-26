import ast
import json
import os
import pathlib
import pickle
import sys
import types

import pytest
import torch
from safetensors.torch import load_file as safetensors_load_file

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import checkpoints
from config import Config
from model import Model


def _tiny_cfg(**overrides) -> Config:
    params = dict(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=32,
        sliding_window=16,
        global_attention_every=2,
        attn_res_blocks=2,
        tie_embeddings=True,
        compile_model=False,
        micro_batch_size=2,
        grad_accum_steps=1,
    )
    params.update(overrides)
    return Config(**params)


def _write_fake_pickle_file(path: pathlib.Path) -> pathlib.Path:
    class _ExploitPayload:
        def __reduce__(self):
            return (RuntimeError, ("pickle_rce_executed",))

    path.write_bytes(pickle.dumps({"model": {}, "exploit": _ExploitPayload()}))
    return path


def test_v2_checkpoint_contract_roundtrip_and_strict_json(tmp_path: pathlib.Path) -> None:
    cfg = _tiny_cfg()
    model = Model(cfg)
    ref_model = Model(cfg)
    ref_model.load_state_dict(model.state_dict())

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95))
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(x)
    loss = logits.float().pow(2).mean()
    loss.backward()
    opt.step()

    rng_state = torch.get_rng_state()
    ckpt_dir = tmp_path / "pretrain" / "latest"
    payload = checkpoints.build_payload(
        cfg,
        "pretrain",
        step=7,
        model=model,
        complete=True,
        metrics={"loss": 1.25},
        tokens_seen=128,
        optimizer=opt.state_dict(),
        ref_model=ref_model.state_dict(),
        rng_torch=rng_state,
    )
    checkpoints.save_payload(str(ckpt_dir), payload)

    assert ckpt_dir.is_dir()
    assert (ckpt_dir / "model.safetensors").is_file()
    assert (ckpt_dir / "optimizer.safetensors").is_file()
    assert (ckpt_dir / "metadata.json").is_file()
    assert checkpoints.is_checkpoint_dir(str(ckpt_dir))

    meta = json.loads((ckpt_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["format"] == "reasoning-lm-checkpoint-v2"
    assert meta["stage"] == "pretrain"
    assert meta["step"] == 7
    assert meta["complete"] is True
    assert "lm_head.weight" in meta["shared_tensors"]

    raw_model_tensors = safetensors_load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
    assert "tok_emb.weight" in raw_model_tensors
    assert "lm_head.weight" not in raw_model_tensors

    loaded = checkpoints.load_payload(str(ckpt_dir), map_location="cpu")
    assert loaded["format"] == "reasoning-lm-checkpoint-v2"
    assert loaded["step"] == 7
    assert loaded["tokens_seen"] == 128
    assert torch.equal(loaded["rng_torch"], rng_state)

    reloaded_model = Model(cfg)
    reloaded_model.load_state_dict(loaded["model"], strict=True)
    for key, orig_tensor in model.state_dict().items():
        assert torch.equal(reloaded_model.state_dict()[key], orig_tensor)

    reloaded_opt = torch.optim.AdamW(reloaded_model.parameters(), lr=1e-3, betas=(0.9, 0.95))
    reloaded_opt.load_state_dict(loaded["optimizer"])
    assert reloaded_opt.param_groups[0]["betas"] == (0.9, 0.95)


def test_metadata_allow_nan_false_enforced_on_save_and_load(tmp_path: pathlib.Path) -> None:
    cfg = _tiny_cfg()
    model = Model(cfg)
    ckpt_dir = tmp_path / "nan_ckpt"

    bad_payload = checkpoints.build_payload(
        cfg,
        "pretrain",
        step=1,
        model=model,
        metrics={"loss": float("nan")},
    )
    with pytest.raises((checkpoints.CheckpointFormatError, ValueError)):
        checkpoints.save_payload(str(ckpt_dir), bad_payload)
    assert not ckpt_dir.exists()

    good_payload = checkpoints.build_payload(cfg, "pretrain", step=1, model=model, metrics={"loss": 1.0})
    checkpoints.save_payload(str(ckpt_dir), good_payload)

    meta_path = ckpt_dir / "metadata.json"
    tampered = meta_path.read_text(encoding="utf-8").replace("1.0", "NaN")
    meta_path.write_text(tampered, encoding="utf-8")

    with pytest.raises(checkpoints.CheckpointFormatError):
        checkpoints.load_payload(str(ckpt_dir), map_location="cpu")


def test_save_payload_rejects_pt_and_pickle_paths(tmp_path: pathlib.Path) -> None:
    cfg = _tiny_cfg()
    model = Model(cfg)
    payload = checkpoints.build_payload(cfg, "pretrain", step=1, model=model)
    for bad_name in ("latest.pt", "best.pth", "weights.pkl", "pytorch_model.bin"):
        with pytest.raises(checkpoints.CheckpointFormatError):
            checkpoints.save_payload(str(tmp_path / bad_name), payload)


def test_export_and_resume_reject_pickle_files(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Consumer test that MUST fail if pickle rejection or safetensors migration is removed."""
    import export
    import grpo
    import grpo_r2
    import polish
    import sft
    import train

    pickle_ckpt = _write_fake_pickle_file(tmp_path / "malicious.pt")
    zip_pickle_ckpt = tmp_path / "legacy_torch.pt"
    torch.save({"model": {"w": torch.zeros(2)}, "step": 1}, zip_pickle_ckpt)

    def _forbid_torch_load(*args, **kwargs):
        raise AssertionError("torch.load must never be called when loading checkpoints")

    monkeypatch.setattr(torch, "load", _forbid_torch_load)

    cfg = _tiny_cfg()
    model = Model(cfg)
    muon, adam = train.build_optimizers(model, cfg)
    dummy_tok = types.SimpleNamespace(pad_token_id=0, eos_token_id=1, bos_token_id=1)

    for bad_ckpt in (pickle_ckpt, zip_pickle_ckpt):
        with pytest.raises(ValueError):
            checkpoints.load_payload(str(bad_ckpt), map_location="cpu")

        with pytest.raises(ValueError):
            export.export_checkpoint(str(bad_ckpt), str(tmp_path / "exported"), save_tokenizer=False)

        with pytest.raises(ValueError):
            train.load_model_checkpoint(str(bad_ckpt), model, torch.device("cpu"))

        with pytest.raises(ValueError):
            train.load_checkpoint(str(bad_ckpt), model, muon, adam, torch.device("cpu"))

        with pytest.raises(ValueError):
            sft.train_sft(cfg, dummy_tok, device=torch.device("cpu"), checkpoint=str(bad_ckpt))

        with pytest.raises(ValueError):
            grpo.train_grpo(cfg, dummy_tok, device=torch.device("cpu"), checkpoint=str(bad_ckpt))

        with pytest.raises(ValueError):
            polish.train_polish(cfg, dummy_tok, device=torch.device("cpu"), checkpoint=str(bad_ckpt))

        with pytest.raises(ValueError):
            grpo_r2.train_grpo_r2(cfg, dummy_tok, device=torch.device("cpu"), checkpoint=str(bad_ckpt))


def test_train_checkpoint_and_export_roundtrip_cpu(tmp_path: pathlib.Path) -> None:
    import export
    import train

    cfg = _tiny_cfg()
    model = Model(cfg)
    muon, adam = train.build_optimizers(model, cfg)

    x = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(x)
    logits.float().pow(2).mean().backward()
    muon.step()
    adam.step()

    ckpt_dir = tmp_path / "pretrain" / "latest"
    train.save_checkpoint(
        str(ckpt_dir),
        step=3,
        tokens_seen=96,
        model=model,
        muon=muon,
        adam=adam,
        cfg=cfg,
        complete=True,
        metrics={"loss": 2.5},
    )

    resumed_model = Model(cfg)
    resumed_muon, resumed_adam = train.build_optimizers(resumed_model, cfg)
    step, tokens_seen = train.load_checkpoint(str(ckpt_dir), resumed_model, resumed_muon, resumed_adam, torch.device("cpu"))
    assert step == 3
    assert tokens_seen == 96
    for key, orig_tensor in model.state_dict().items():
        assert torch.equal(resumed_model.state_dict()[key], orig_tensor)

    export_dir = tmp_path / "hf_export"
    export.export_checkpoint(str(ckpt_dir), str(export_dir), save_tokenizer=False)
    assert (export_dir / "model.safetensors").is_file()
    assert not (export_dir / "pytorch_model.bin").exists()
    hf_weights = safetensors_load_file(str(export_dir / "model.safetensors"), device="cpu")
    assert "inner.tok_emb.weight" in hf_weights
    assert torch.equal(hf_weights["inner.tok_emb.weight"], model.tok_emb.weight.detach().cpu())


def test_no_torch_load_or_save_in_runtime_modules() -> None:
    target_files = (
        "checkpoints.py",
        "train.py",
        "sft.py",
        "grpo.py",
        "polish.py",
        "grpo_r2.py",
        "export.py",
    )
    forbidden_calls: list[str] = []
    for rel in target_files:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {"load", "save"}:
                if isinstance(node.value, ast.Name) and node.value.id == "torch":
                    forbidden_calls.append(f"{rel}:{node.lineno}: torch.{node.attr}")
    assert forbidden_calls == [], f"Forbidden pickle checkpoint calls found: {forbidden_calls}"
