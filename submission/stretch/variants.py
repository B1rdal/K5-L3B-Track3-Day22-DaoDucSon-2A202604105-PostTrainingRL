"""Optional JSON answer contract and fixed-length loss normalization."""

import json
import re

from rlvr.objectives import aggregate_loss


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def verify_json(text, answer):
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not re.fullmatch(r"0|-?[1-9][0-9]*", answer):
        return 0.0
    try:
        obj = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(obj, dict) or set(obj) != {"net_quantity"}:
        return 0.0
    value = obj["net_quantity"]
    return float(type(value) is int and str(value) == answer)


def fixed_length_loss(losses, mask, max_length):
    """Dr. GRPO loss aggregation with a fixed denominator per completion."""
    if type(max_length) is not int or max_length < 1:
        raise ValueError("expected a positive maximum length")
    token_mean = aggregate_loss(losses, mask, "dapo")
    if any(len(row) > max_length for row in losses):
        raise ValueError("completion exceeds maximum length")
    token_count = sum(sum(row) for row in mask)
    return token_mean * token_count / (len(losses) * max_length) if losses else 0.0
