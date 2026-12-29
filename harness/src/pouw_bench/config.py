"""Load the declarative shape workload configuration."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .records import Shape


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def load_shapes(path: Path) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("shape config must be a JSON object")
    for key in ("m_values", "ops", "layers", "lm_head_per_token", "provenance"):
        if key not in cfg:
            raise ValueError(f"shape config missing field: {key}")

    m_values = cfg["m_values"]
    if (
        not isinstance(m_values, list)
        or not m_values
        or not all(_is_positive_int(m) for m in m_values)
    ):
        raise ValueError("m_values must be a non-empty list of positive integers")
    if len(set(m_values)) != len(m_values):
        raise ValueError("m_values must not contain duplicates")

    ops = cfg["ops"]
    if not isinstance(ops, list) or not ops:
        raise ValueError("ops must be a non-empty list")
    seen_ops: set[str] = set()
    for op in ops:
        if not isinstance(op, dict):
            raise ValueError("each op must be a JSON object")
        for key in ("op", "k", "n", "per_layer"):
            if key not in op:
                raise ValueError(f"shape op missing field: {key}")
        if not isinstance(op["op"], str) or not op["op"]:
            raise ValueError("op name must be a non-empty string")
        if op["op"] in seen_ops:
            raise ValueError(f"duplicate op name: {op['op']}")
        seen_ops.add(op["op"])
        if not _is_positive_int(op["k"]) or not _is_positive_int(op["n"]):
            raise ValueError(f"op {op['op']} must have positive k and n")
        if (
            not isinstance(op["per_layer"], int)
            or isinstance(op["per_layer"], bool)
            or op["per_layer"] < 0
        ):
            raise ValueError(f"op {op['op']} per_layer must be a non-negative integer")

    return cfg


def iter_shapes(cfg: dict[str, Any]) -> Iterator[Shape]:
    for op in cfg["ops"]:
        for m in cfg["m_values"]:
            yield Shape(op=op["op"], m=m, k=op["k"], n=op["n"])
