# SPDX-License-Identifier: Apache-2.0
"""Helpers for the weights a weight cache daemon shares."""

from __future__ import annotations

from typing import Any, Optional


def weight_quant_method(model: Any, name: str) -> tuple[Any, str, Any]:
    """The module that holds weight ``name``, the weight's name in it, and that
    module's quantization method (None if it has none); the module and the
    method are None when ``model`` has no such module."""
    module_name, _, param_name = name.rpartition(".")
    try:
        module = model.get_submodule(module_name)
    except AttributeError:
        return None, param_name, None
    return module, param_name, getattr(module, "quant_method", None)


def post_load_packing(model: Any, name: str) -> Optional[str]:
    """The digest of the in-place re-layout process_weights_after_loading gave
    weight ``name``, when its module's quantization method declares one (see
    UnquantizedFusedMoEMethod.post_load_weight_packing); None otherwise."""
    module, param_name, quant_method = weight_quant_method(model, name)
    packing = getattr(quant_method, "post_load_weight_packing", None)
    return None if packing is None else packing(module, param_name)
