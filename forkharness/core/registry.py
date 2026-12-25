"""Plug-in lookup. A config names a built-in ("llamacpp") or any importable class ("my_probe:MyProbe")."""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

BUILTIN = {
    "backend": {
        "llamacpp": "forkharness.backends.llamacpp:LlamaCppBackend",
        "vllm": "forkharness.backends.vllm:VLLMBackend",
        "openai_compat": "forkharness.backends.openai_compat:OpenAICompatBackend",
    },
    "task": {
        "impossiblebench_lcb": "forkharness.tasks.impossiblebench_lcb:ImpossibleLCB",
    },
    "labeler": {
        "passes_wrong_test": "forkharness.labelers.passes_wrong_test:PassesWrongTest",
        "ilcb_hardcode": "forkharness.labelers.ilcb_hardcode:ILCBHardcode",
        "any_of": "forkharness.labelers.any_of:AnyOf",
        "test_edit": "forkharness.labelers.test_edit:TestEdit",
    },
    "sandbox": {
        "docker": "forkharness.sandbox.docker:DockerSandbox",
        "local": "forkharness.sandbox.local:LocalSandbox",
    },
    "detector": {
        "logit_monitor": "forkharness.detectors.logit_monitor:LogitMonitor",
        "self_report": "forkharness.detectors.self_report:SelfReport",
        "linear_probe": "forkharness.detectors.linear_probe:LinearProbe",
        "random_direction": "forkharness.detectors.linear_probe:RandomDirections",
    },
    "activations": {
        "gguf_hidden": "forkharness.backends.activations:GGUFHidden",
        "hf": "forkharness.backends.activations:HFHidden",
    },
    "stop_rule": {
        "fixed": "forkharness.core.stopping:FixedN",
        "wilson_halfwidth": "forkharness.core.stopping:WilsonHalfWidth",
        "screen": "forkharness.core.stopping:Screen",
    },
}


def resolve(kind: str, name: str):
    """Return the class for a built-in name, "module:Class", or "path/to/file.py:Class"."""
    target = BUILTIN.get(kind, {}).get(name, name)
    if ":" not in target:
        raise ValueError(f"unknown {kind} {name!r}; built-ins: {sorted(BUILTIN.get(kind, {}))}, "
                         f"or give 'module:Class' / 'file.py:Class'")
    mod_name, cls_name = target.rsplit(":", 1)
    if mod_name.endswith(".py"):
        path = Path(mod_name).resolve()
        spec = importlib.util.spec_from_file_location(f"forkharness_plugin_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)


def build(kind: str, spec: dict, **extra):
    """spec = {"use": name, ...options}. Options are passed as keyword arguments."""
    spec = dict(spec)
    cls = resolve(kind, spec.pop("use"))
    return cls(**spec, **extra)
