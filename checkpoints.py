import json
import math
import os
import shutil
import tempfile
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

FORMAT = "reasoning-lm-checkpoint-v2"
MODEL_WEIGHTS_FILENAME = "model.safetensors"
OPTIMIZER_WEIGHTS_FILENAME = "optimizer.safetensors"
METADATA_FILENAME = "metadata.json"
TOKENIZER_NAME = "microsoft/Phi-3-mini-4k-instruct"
STAGES = ("pretrain", "sft", "grpo", "polish", "grpo_r2")

_FORBIDDEN_PICKLE_EXTENSIONS = (".pt", ".pth", ".pkl", ".pickle", ".bin", ".ckpt")
_RESERVED_SENTINELS = frozenset({"__tensor__", "__tuple__", "__int_dict__"})


class CheckpointFormatError(ValueError):
    """Raised when a checkpoint violates the reasoning-lm-checkpoint-v2 contract."""


def _has_forbidden_pickle_extension(path: str) -> bool:
    normalized = os.path.normpath(path).lower()
    return normalized.endswith(_FORBIDDEN_PICKLE_EXTENSIONS)


def _normalize_device(map_location: str | torch.device | int | None) -> str:
    if map_location is None:
        return "cpu"
    if isinstance(map_location, int):
        return f"cuda:{map_location}"
    dev = torch.device(map_location)
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return f"cuda:{idx}"
    return str(dev)


def _reject_json_constant(token: str) -> None:
    raise CheckpointFormatError(f"Non-finite JSON constant '{token}' is forbidden in {METADATA_FILENAME}")


def _validate_target_path(path: str) -> str:
    if not path or not isinstance(path, str):
        raise CheckpointFormatError("Checkpoint path must be a non-empty string")
    clean = path.rstrip("/\\") or path
    if _has_forbidden_pickle_extension(clean):
        raise CheckpointFormatError(
            f"Refusing to write pickle/legacy checkpoint path '{path}'; "
            f"use a directory path for {FORMAT}"
        )
    if os.path.exists(clean) and not os.path.isdir(clean):
        raise CheckpointFormatError(
            f"Refusing to overwrite non-directory file '{path}' with {FORMAT} checkpoint directory"
        )
    return clean


def _validate_checkpoint_dir(path: str) -> tuple[str, str, str]:
    if not path or not isinstance(path, str):
        raise CheckpointFormatError("Checkpoint path must be a non-empty string")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
    if _has_forbidden_pickle_extension(path) or not os.path.isdir(path):
        raise CheckpointFormatError(
            f"Unsupported checkpoint '{path}': pickle/legacy file formats are rejected; "
            f"expected a {FORMAT} directory containing {MODEL_WEIGHTS_FILENAME}, "
            f"{OPTIMIZER_WEIGHTS_FILENAME}, and {METADATA_FILENAME}"
        )
    model_path = os.path.join(path, MODEL_WEIGHTS_FILENAME)
    opt_path = os.path.join(path, OPTIMIZER_WEIGHTS_FILENAME)
    meta_path = os.path.join(path, METADATA_FILENAME)
    for req_name, req_path in (
        (MODEL_WEIGHTS_FILENAME, model_path),
        (OPTIMIZER_WEIGHTS_FILENAME, opt_path),
        (METADATA_FILENAME, meta_path),
    ):
        if not os.path.isfile(req_path):
            raise CheckpointFormatError(
                f"Invalid {FORMAT} checkpoint directory '{path}': missing required file '{req_name}'"
            )
    return model_path, opt_path, meta_path


def _extract_model_tensors(state: dict) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    if not isinstance(state, dict):
        raise CheckpointFormatError(f"Expected model state_dict to be a dict, got {type(state).__name__}")
    model_tensors: dict[str, torch.Tensor] = {}
    shared_tensors: dict[str, str] = {}
    seen_exact: dict[tuple[int, tuple[int, ...], str], str] = {}
    seen_storages: set[int] = set()
    for key, value in state.items():
        if not isinstance(key, str):
            raise CheckpointFormatError(f"Model state_dict key must be str, got {type(key).__name__}")
        if not isinstance(value, torch.Tensor):
            raise CheckpointFormatError(
                f"Model state_dict value for '{key}' must be torch.Tensor, got {type(value).__name__}"
            )
        tensor = value.detach().cpu().contiguous()
        if tensor.numel() > 0:
            sig = (tensor.data_ptr(), tuple(tensor.shape), str(tensor.dtype))
            if sig in seen_exact:
                shared_tensors[key] = seen_exact[sig]
                continue
            storage_ptr = tensor.untyped_storage().data_ptr()
            if storage_ptr in seen_storages:
                tensor = tensor.clone()
                sig = (tensor.data_ptr(), tuple(tensor.shape), str(tensor.dtype))
                storage_ptr = tensor.untyped_storage().data_ptr()
            seen_exact[sig] = key
            seen_storages.add(storage_ptr)
        model_tensors[key] = tensor
    return model_tensors, shared_tensors


def _encode_aux_value(
    obj,
    *,
    prefix: str,
    aux_tensors: dict[str, torch.Tensor],
    seen_exact: dict[tuple[int, tuple[int, ...], str], str],
    seen_storages: set[int],
):
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise CheckpointFormatError(f"Non-finite float value ({obj}) is forbidden at '{prefix}'")
        return obj
    if isinstance(obj, torch.Tensor):
        tensor = obj.detach().cpu().contiguous()
        if tensor.numel() > 0:
            sig = (tensor.data_ptr(), tuple(tensor.shape), str(tensor.dtype))
            if sig in seen_exact:
                return {"__tensor__": seen_exact[sig]}
            storage_ptr = tensor.untyped_storage().data_ptr()
            if storage_ptr in seen_storages:
                tensor = tensor.clone()
                sig = (tensor.data_ptr(), tuple(tensor.shape), str(tensor.dtype))
                storage_ptr = tensor.untyped_storage().data_ptr()
            key = prefix
            suffix = 0
            while key in aux_tensors:
                suffix += 1
                key = f"{prefix}#{suffix}"
            seen_exact[sig] = key
            seen_storages.add(storage_ptr)
            aux_tensors[key] = tensor
            return {"__tensor__": key}
        key = prefix
        suffix = 0
        while key in aux_tensors:
            suffix += 1
            key = f"{prefix}#{suffix}"
        aux_tensors[key] = tensor
        return {"__tensor__": key}
    if isinstance(obj, tuple):
        return {
            "__tuple__": [
                _encode_aux_value(
                    item,
                    prefix=f"{prefix}.{i}",
                    aux_tensors=aux_tensors,
                    seen_exact=seen_exact,
                    seen_storages=seen_storages,
                )
                for i, item in enumerate(obj)
            ]
        }
    if isinstance(obj, list):
        return [
            _encode_aux_value(
                item,
                prefix=f"{prefix}.{i}",
                aux_tensors=aux_tensors,
                seen_exact=seen_exact,
                seen_storages=seen_storages,
            )
            for i, item in enumerate(obj)
        ]
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj.keys()):
            encoded = {}
            for k, v in obj.items():
                if k in _RESERVED_SENTINELS:
                    raise CheckpointFormatError(f"Reserved metadata key '{k}' is forbidden at '{prefix}'")
                encoded[k] = _encode_aux_value(
                    v,
                    prefix=f"{prefix}.{k}",
                    aux_tensors=aux_tensors,
                    seen_exact=seen_exact,
                    seen_storages=seen_storages,
                )
            return encoded
        if all(isinstance(k, int) and not isinstance(k, bool) for k in obj.keys()):
            return {
                "__int_dict__": [
                    [
                        k,
                        _encode_aux_value(
                            v,
                            prefix=f"{prefix}.i{k}",
                            aux_tensors=aux_tensors,
                            seen_exact=seen_exact,
                            seen_storages=seen_storages,
                        ),
                    ]
                    for k, v in obj.items()
                ]
            }
        raise CheckpointFormatError(f"Unsupported dict key types at '{prefix}': expected all str or all int")
    raise CheckpointFormatError(
        f"Unsupported non-JSON/non-tensor value of type {type(obj).__name__} at '{prefix}'"
    )


def _decode_aux_value(obj, aux_tensors: dict[str, torch.Tensor]):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, list):
        return [_decode_aux_value(item, aux_tensors) for item in obj]
    if isinstance(obj, dict):
        if len(obj) == 1:
            if "__tensor__" in obj:
                key = obj["__tensor__"]
                if not isinstance(key, str) or key not in aux_tensors:
                    raise CheckpointFormatError(
                        f"Missing tensor '{key}' in {OPTIMIZER_WEIGHTS_FILENAME}"
                    )
                return aux_tensors[key]
            if "__tuple__" in obj:
                items = obj["__tuple__"]
                if not isinstance(items, list):
                    raise CheckpointFormatError("Invalid __tuple__ encoding in metadata.json")
                return tuple(_decode_aux_value(item, aux_tensors) for item in items)
            if "__int_dict__" in obj:
                pairs = obj["__int_dict__"]
                if not isinstance(pairs, list):
                    raise CheckpointFormatError("Invalid __int_dict__ encoding in metadata.json")
                out = {}
                for entry in pairs:
                    if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], int):
                        raise CheckpointFormatError("Invalid __int_dict__ entry in metadata.json")
                    out[entry[0]] = _decode_aux_value(entry[1], aux_tensors)
                return out
        return {k: _decode_aux_value(v, aux_tensors) for k, v in obj.items()}
    raise CheckpointFormatError(f"Unexpected decoded JSON type: {type(obj).__name__}")


def is_checkpoint_dir(path: str) -> bool:
    if not path or not isinstance(path, str) or _has_forbidden_pickle_extension(path):
        return False
    return (
        os.path.isdir(path)
        and os.path.isfile(os.path.join(path, MODEL_WEIGHTS_FILENAME))
        and os.path.isfile(os.path.join(path, OPTIMIZER_WEIGHTS_FILENAME))
        and os.path.isfile(os.path.join(path, METADATA_FILENAME))
    )


def stage_paths(cfg, stage: str) -> tuple[str, str, str]:
    latest = {
        "pretrain": cfg.pretrain_output,
        "sft": cfg.sft_output,
        "grpo": cfg.grpo_output,
        "polish": cfg.polish_output,
        "grpo_r2": cfg.grpo_r2_output,
    }[stage]
    latest_clean = latest.rstrip("/\\") or latest
    directory = os.path.dirname(latest_clean) or os.path.join(cfg.ckpt_dir, stage)
    return latest_clean, os.path.join(directory, "best"), os.path.join(directory, "status.json")


def stage_handoff_path(cfg, stage: str) -> str:
    latest, best, _ = stage_paths(cfg, stage)
    return latest if is_checkpoint_dir(latest) else best


def build_payload(cfg, stage: str, step: int, model, *, complete: bool = False, metrics: dict | None = None, **extra) -> dict:
    payload = {
        "format": FORMAT,
        "stage": stage,
        "step": int(step),
        "complete": bool(complete),
        "model_class": "model.Model",
        "tokenizer": TOKENIZER_NAME,
        "config": vars(cfg).copy(),
        "metrics": dict(metrics or {}),
        "model": model.state_dict(),
    }
    payload.update(extra)
    return payload


def save_payload(path: str, payload: dict) -> None:
    target_dir = _validate_target_path(path)
    if not isinstance(payload, dict) or "model" not in payload:
        raise CheckpointFormatError("Checkpoint payload must be a dict containing 'model'")

    model_tensors, shared_tensors = _extract_model_tensors(payload["model"])
    aux_tensors: dict[str, torch.Tensor] = {}
    seen_exact: dict[tuple[int, tuple[int, ...], str], str] = {}
    seen_storages: set[int] = set()

    extra_encoded: dict[str, object] = {}
    core_keys = {"format", "stage", "step", "complete", "model_class", "tokenizer", "config", "metrics", "model"}
    for key, value in payload.items():
        if key in core_keys:
            continue
        extra_encoded[key] = _encode_aux_value(
            value,
            prefix=key,
            aux_tensors=aux_tensors,
            seen_exact=seen_exact,
            seen_storages=seen_storages,
        )

    metadata = {
        "format": FORMAT,
        "stage": payload.get("stage"),
        "step": int(payload.get("step", 0)),
        "complete": bool(payload.get("complete", False)),
        "model_class": payload.get("model_class", "model.Model"),
        "tokenizer": payload.get("tokenizer", TOKENIZER_NAME),
        "config": _encode_aux_value(
            payload.get("config") or {},
            prefix="config",
            aux_tensors=aux_tensors,
            seen_exact=seen_exact,
            seen_storages=seen_storages,
        ),
        "metrics": _encode_aux_value(
            payload.get("metrics") or {},
            prefix="metrics",
            aux_tensors=aux_tensors,
            seen_exact=seen_exact,
            seen_storages=seen_storages,
        ),
        "shared_tensors": shared_tensors,
        "extra": extra_encoded,
    }

    metadata_json = json.dumps(metadata, indent=2, allow_nan=False)

    parent = os.path.dirname(os.path.abspath(target_dir))
    os.makedirs(parent, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix=f".{os.path.basename(target_dir)}.tmp.", dir=parent)
    backup_dir: str | None = None
    try:
        safetensors_save_file(model_tensors, os.path.join(tmp_dir, MODEL_WEIGHTS_FILENAME))
        safetensors_save_file(aux_tensors, os.path.join(tmp_dir, OPTIMIZER_WEIGHTS_FILENAME))
        with open(os.path.join(tmp_dir, METADATA_FILENAME), "w", encoding="utf-8") as f:
            f.write(metadata_json)

        if os.path.exists(target_dir):
            backup_dir = f"{tmp_dir}.old"
            os.replace(target_dir, backup_dir)
        os.replace(tmp_dir, target_dir)
        if backup_dir is not None and os.path.exists(backup_dir):
            shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        if backup_dir is not None and os.path.exists(backup_dir) and not os.path.exists(target_dir):
            os.replace(backup_dir, target_dir)
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def load_payload(
    path: str,
    map_location: str | torch.device | int | None = "cpu",
    *,
    include_optimizer: bool = True,
) -> dict:
    model_path, opt_path, meta_path = _validate_checkpoint_dir(path)
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.loads(f.read(), parse_constant=_reject_json_constant)
    except CheckpointFormatError:
        raise
    except Exception as exc:
        raise CheckpointFormatError(f"Failed to parse {METADATA_FILENAME} in '{path}': {exc}") from exc

    if not isinstance(metadata, dict):
        raise CheckpointFormatError(f"{METADATA_FILENAME} in '{path}' must be a JSON object")
    if metadata.get("format") != FORMAT:
        raise CheckpointFormatError(
            f"Unsupported checkpoint format '{metadata.get('format')}' in '{path}'; expected '{FORMAT}'"
        )

    device_str = _normalize_device(map_location)
    try:
        model_state = safetensors_load_file(model_path, device=device_str)
    except SafetensorError as exc:
        raise CheckpointFormatError(f"Invalid {MODEL_WEIGHTS_FILENAME} in '{path}': {exc}") from exc

    shared_tensors = metadata.get("shared_tensors") or {}
    if not isinstance(shared_tensors, dict):
        raise CheckpointFormatError(f"Invalid 'shared_tensors' field in {METADATA_FILENAME}")
    for alias_key, canonical_key in shared_tensors.items():
        if canonical_key not in model_state:
            raise CheckpointFormatError(
                f"Shared tensor target '{canonical_key}' for '{alias_key}' missing from {MODEL_WEIGHTS_FILENAME}"
            )
        model_state[alias_key] = model_state[canonical_key]

    payload = {
        "format": metadata["format"],
        "stage": metadata.get("stage"),
        "step": int(metadata.get("step", 0)),
        "complete": bool(metadata.get("complete", False)),
        "model_class": metadata.get("model_class", "model.Model"),
        "tokenizer": metadata.get("tokenizer", TOKENIZER_NAME),
        "config": metadata.get("config") or {},
        "metrics": metadata.get("metrics") or {},
        "model": model_state,
    }

    if include_optimizer:
        try:
            aux_tensors = safetensors_load_file(opt_path, device=device_str)
        except SafetensorError as exc:
            raise CheckpointFormatError(f"Invalid {OPTIMIZER_WEIGHTS_FILENAME} in '{path}': {exc}") from exc
        extra = metadata.get("extra") or {}
        if not isinstance(extra, dict):
            raise CheckpointFormatError(f"Invalid 'extra' field in {METADATA_FILENAME}")
        for key, encoded_val in extra.items():
            payload[key] = _decode_aux_value(encoded_val, aux_tensors)

    return payload


def load_model_state(path: str, map_location: str | torch.device | int | None = "cpu") -> dict[str, torch.Tensor]:
    return load_payload(path, map_location=map_location, include_optimizer=False)["model"]


def read_status(cfg, stage: str) -> dict:
    _, _, status_path = stage_paths(cfg, stage)
    if not os.path.exists(status_path):
        return {}
    try:
        with open(status_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_status(cfg, stage: str, *, complete: bool, step: int, metric_name: str | None = None, latest_metric=None, best_metric=None) -> None:
    latest, best, status_path = stage_paths(cfg, stage)
    parent = os.path.dirname(status_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    data = {
        "stage": stage,
        "complete": bool(complete),
        "step": int(step),
        "metric_name": metric_name,
        "latest_metric": latest_metric,
        "best_metric": best_metric,
        "latest": latest,
        "best": best,
    }
    tmp_path = f"{status_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp_path, status_path)


def stage_complete(cfg, stage: str) -> bool:
    latest, _, status_path = stage_paths(cfg, stage)
    if not is_checkpoint_dir(latest) or not os.path.isfile(status_path):
        return False
    return bool(read_status(cfg, stage).get("complete"))
