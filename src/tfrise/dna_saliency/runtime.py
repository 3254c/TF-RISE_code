"""Process policy for native DNA saliency (stdlib only).

Call configure_runtime() before importing JAX, then verify_runtime() after JAX
import and before further compilation/execution. Reconfiguration is a read-only
verification after this module has configured the same process successfully.
The Encoder remains responsible for software versions, GPU authorization,
parameter/compute precision and sequence shape checks; merge this receipt into
its provenance. This module neither imports JAX nor initializes a backend.
The default uses the original XLA GPU settings, without a bitwise guarantee.
Set TFRISE_DNA_RUNTIME_MODE=deterministic before setup to request the slower
deterministic implementations explicitly.
"""
from __future__ import annotations

from copy import deepcopy
import os
import sys
from threading import RLock
from types import MappingProxyType


MODE_ENVIRONMENT = "TFRISE_DNA_RUNTIME_MODE"
XLA_FLAGS = ""
DETERMINISTIC_XLA_FLAGS = "--xla_gpu_exclude_nondeterministic_ops=true"
REQUIRED_ENVIRONMENT = MappingProxyType({
    MODE_ENVIRONMENT: "native",
    "XLA_FLAGS": XLA_FLAGS,
    "JAX_PLATFORMS": "cuda",
    "JAX_ENABLE_X64": "false",
    "XLA_CLIENT_MEM_FRACTION": "0.95",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
    "JAX_ENABLE_COMPILATION_CACHE": "true",
})
DETERMINISTIC_ENVIRONMENT = MappingProxyType(dict(REQUIRED_ENVIRONMENT) | {
    MODE_ENVIRONMENT: "deterministic",
    "XLA_FLAGS": DETERMINISTIC_XLA_FLAGS,
    "JAX_ENABLE_COMPILATION_CACHE": "false",
})
FORBIDDEN_ENVIRONMENT = (
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "JAX_SKIP_CUDA_CONSTRAINTS_CHECK",
    "JAX_DEFAULT_MATMUL_PRECISION",
)
# Observe inherited loader/device/cache settings without changing them. Any new,
# removed or changed JAX/XLA/CUDA/cuBLAS option after setup is also rejected.
_ENVIRONMENT_PREFIXES = ("JAX_", "XLA_", "CUDA_", "CUBLAS_")
_OBSERVED_ENVIRONMENT = ("LD_LIBRARY_PATH", "LD_PRELOAD", "JAX_COMPILATION_CACHE_DIR")
_lock = RLock()
_receipt = None


class RuntimeConfigurationError(RuntimeError):
    """The current process cannot satisfy the recorded native runtime policy."""


def _snapshot():
    keys = set(REQUIRED_ENVIRONMENT) | set(FORBIDDEN_ENVIRONMENT) | set(_OBSERVED_ENVIRONMENT)
    keys.update(key for key in os.environ if key.startswith(_ENVIRONMENT_PREFIXES))
    return {key: os.environ.get(key) for key in sorted(keys)}


def _loaded_jax_modules():
    return sorted(name for name in tuple(sys.modules)
                  if name in ("jax", "jaxlib", "jax_plugins")
                  or name.startswith(("jax.", "jaxlib.", "jax_plugins.")))


def _validate_initial_environment(snapshot, required):
    errors = []
    for key in FORBIDDEN_ENVIRONMENT:
        if snapshot[key] is not None:
            errors.append("Forbidden environment override: " + key)
    for key, expected in required.items():
        actual = snapshot[key]
        # Empty XLA_FLAGS means no supplied flags; all other supplied values
        # must match literally. Reject additional/duplicate/alternative flags.
        if actual is not None and actual != expected and not (key == "XLA_FLAGS" and actual == ""):
            errors.append("Conflicting environment setting: " + key)
    if errors:
        raise RuntimeConfigurationError("; ".join(errors))


def _observed_jax_config():
    module = sys.modules.get("jax")
    if module is None:
        return None
    config = getattr(module, "config", None)
    if config is None:
        raise RuntimeConfigurationError("JAX import is incomplete; configuration cannot be verified")
    expected = {
        "jax_platforms": "cuda",
        "jax_enable_x64": False,
        "jax_enable_compilation_cache": _receipt["persistent_compilation_cache"],
        "jax_compilation_cache_dir": _receipt["compilation_cache_directory"],
        "jax_default_matmul_precision": None,
    }
    observed = {}
    for key, value in expected.items():
        try:
            observed[key] = getattr(config, key)
        except AttributeError as error:
            raise RuntimeConfigurationError("JAX configuration field unavailable: " + key) from error
        if type(observed[key]) is not type(value) or observed[key] != value:
            raise RuntimeConfigurationError("JAX configuration changed or differs: " + key)
    return observed


def _verify_locked():
    if _receipt is None:
        raise RuntimeConfigurationError("configure_runtime() must succeed before runtime verification")
    if os.getpid() != _receipt["pid"]:
        raise RuntimeConfigurationError("Runtime receipt belongs to another process; use a fresh interpreter")
    current = _snapshot()
    expected = _receipt["effective_environment"]
    changed = sorted(key for key in set(current) | set(expected) if current.get(key) != expected.get(key))
    if changed:
        raise RuntimeConfigurationError("Runtime environment changed after configuration: " + ", ".join(changed))
    result = deepcopy(_receipt)
    result["observed_jax_config"] = _observed_jax_config()
    return result


def verify_runtime():
    """Check receipt, environment and any imported JAX config without modifying them."""
    with _lock:
        return _verify_locked()


def configure_runtime():
    """Set the fixed policy once, before JAX import; subsequent calls only verify.

    All ordinary validation precedes mutation. The environment update is a
    transaction with rollback on an application failure. The lock serializes
    calls through this module; unrelated code must not mutate process-global
    os.environ concurrently (Python provides no global atomic environ update).
    """
    global _receipt
    with _lock:
        if _receipt is not None:
            return _verify_locked()
        before = _snapshot()
        mode = before[MODE_ENVIRONMENT]
        if mode is None or mode == "native":
            required = REQUIRED_ENVIRONMENT
        elif mode == "deterministic":
            required = DETERMINISTIC_ENVIRONMENT
        else:
            raise RuntimeConfigurationError("Unknown DNA runtime mode: " + repr(mode))
        _validate_initial_environment(before, required)
        if _loaded_jax_modules():
            raise RuntimeConfigurationError("configure_runtime() must run before any JAX/jaxlib/plugin import")
        if _snapshot() != before:
            raise RuntimeConfigurationError("Runtime environment changed during preflight")
        desired = dict(before)
        desired.update(required)
        try:
            os.environ.update(required)
            if _snapshot() != desired:
                raise RuntimeConfigurationError("Runtime environment changed during configuration")
        except BaseException:
            # Restore exactly the keys owned by this transaction. Do not erase
            # unrelated variables that another component may have introduced.
            for key in required:
                if before[key] is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = before[key]
            raise
        _receipt = {
            "format": "tfrise.dna-runtime.v2",
            "pid": os.getpid(),
            "configured_before_jax_import": True,
            "mode": required[MODE_ENVIRONMENT],
            "deterministic_ops_required": required is DETERMINISTIC_ENVIRONMENT,
            "bitwise_reproducibility_guaranteed": False,
            "xla_flags": required["XLA_FLAGS"],
            "persistent_compilation_cache": required["JAX_ENABLE_COMPILATION_CACHE"] == "true",
            "compilation_cache_directory": desired["JAX_COMPILATION_CACHE_DIR"],
            "native_jax_x64": False,
            "native_precision": "params=float32, compute=bfloat16, output=bfloat16",
            "original_environment": before,
            "effective_environment": desired,
        }
        return deepcopy(_receipt) | {"observed_jax_config": None}
