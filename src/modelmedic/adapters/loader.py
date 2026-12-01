"""Safe model adapter loader with pickle security checks, size cap, and SHA-256 logging."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any

import joblib
from sklearn.base import BaseEstimator

from modelmedic.adapters.base import (
    ModelAdapter,
    ModelLoadError,
    UnsafeModelFileError,
    UnsupportedModelError,
)
from modelmedic.adapters.sklearn_adapter import build_sklearn_adapter

logger = logging.getLogger(__name__)

_PICKLE_EXTENSIONS = {".pkl", ".pickle", ".joblib"}
_DEFAULT_MAX_MODEL_FILE_MB = 500


def _resolve_max_model_mb(explicit_mb: int | None) -> int:
    if explicit_mb is not None:
        return explicit_mb
    raw_env = os.getenv("MAX_MODEL_FILE_MB")
    if raw_env:
        try:
            val = int(raw_env)
            if val > 0:
                return val
        except ValueError:
            pass
    return _DEFAULT_MAX_MODEL_FILE_MB


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_url(raw_path: str | Path) -> bool:
    text = str(raw_path).strip()
    return "://" in text or text.lower().startswith(("http:", "https:", "ftp:", "s3:"))


def _dispatch_loaded_object(obj: Any, path: Path, file_hash: str) -> ModelAdapter:
    """Detect model family from the loaded Python object's class and wrap it."""
    cls_mod = f"{type(obj).__module__}.{type(obj).__name__}"

    if "xgboost" in cls_mod:
        from modelmedic.adapters.xgboost_adapter import build_xgboost_adapter

        return build_xgboost_adapter(obj, source_path=path, file_hash=file_hash)

    if "lightgbm" in cls_mod:
        from modelmedic.adapters.lightgbm_adapter import build_lightgbm_adapter

        return build_lightgbm_adapter(obj, source_path=path, file_hash=file_hash)

    if "catboost" in cls_mod:
        from modelmedic.adapters.catboost_adapter import build_catboost_adapter

        return build_catboost_adapter(obj, source_path=path, file_hash=file_hash)

    if isinstance(obj, BaseEstimator):
        return build_sklearn_adapter(obj, source_path=path, file_hash=file_hash)

    raise UnsupportedModelError(
        f"Loaded object of type '{cls_mod}' from '{path}' is not a supported classification model."
    )


def load_model_adapter(
    path: Path | str,
    *,
    trust_pickle: bool = False,
    max_model_file_mb: int | None = None,
) -> ModelAdapter:
    """Load a trained tabular classification model into the matching ModelAdapter.

    SECURITY WARNING:
        `.pkl`, `.pickle`, and `.joblib` files use Python pickle serialization, which
        can execute arbitrary code during deserialization. Passing `trust_pickle=True`
        is an explicit assertion that *you trust the source of this file*; this loader
        cannot inspect or detect a malicious pickle payload before loading it.
        Prefer native model formats (`.json`/`.ubj`, `.txt`, `.cbm`) whenever possible.
    """
    if _is_url(path):
        raise ModelLoadError(
            f"Remote URLs are not allowed for model loading: '{path}'. "
            "Provide a local file path."
        )

    model_path = Path(path)
    if not model_path.exists() or not model_path.is_file():
        raise ModelLoadError(f"Model file does not exist: '{model_path}'.")

    size_bytes = model_path.stat().st_size
    cap_mb = _resolve_max_model_mb(max_model_file_mb)
    if size_bytes > cap_mb * 1024 * 1024:
        raise ModelLoadError(
            f"Model file '{model_path}' size ({size_bytes / (1024 * 1024):.2f} MB) "
            f"exceeds max_model_file_mb cap ({cap_mb} MB)."
        )

    file_hash = _sha256_file(model_path)
    logger.info(
        "Loading model file path=%s size_bytes=%d sha256=%s",
        model_path,
        size_bytes,
        file_hash,
    )

    suffix = model_path.suffix.lower()

    if suffix in _PICKLE_EXTENSIONS:
        if not trust_pickle:
            raise UnsafeModelFileError(
                f"Refusing to load '{model_path}' ({suffix}): pickle/joblib files can execute "
                "arbitrary code on load. Pass trust_pickle=True only if you explicitly trust "
                "this file, or export to a native format (.json/.ubj, .txt, .cbm)."
            )
        logger.warning(
            "Loading pickle/joblib file '%s' with trust_pickle=True. "
            "trust_pickle=True means the caller trusts this file; ModelMedic cannot detect "
            "a malicious pickle payload.",
            model_path,
        )
        try:
            obj = joblib.load(model_path)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load corrupt or truncated model file '{model_path}': {exc}"
            ) from exc
        return _dispatch_loaded_object(obj, model_path, file_hash)

    if suffix in {".json", ".ubj"}:
        from modelmedic.adapters.xgboost_adapter import load_xgboost_native

        return load_xgboost_native(model_path, file_hash=file_hash)

    if suffix == ".txt":
        from modelmedic.adapters.lightgbm_adapter import load_lightgbm_native

        return load_lightgbm_native(model_path, file_hash=file_hash)

    if suffix == ".cbm":
        from modelmedic.adapters.catboost_adapter import load_catboost_native

        return load_catboost_native(model_path, file_hash=file_hash)

    raise UnsupportedModelError(
        f"Unsupported model file extension '{suffix}' for '{model_path}'. "
        "Supported formats: .pkl/.joblib (sklearn/XGB/LGBM/CatBoost), "
        ".json/.ubj (XGBoost), .txt (LightGBM), .cbm (CatBoost)."
    )
