"""Offline adapter for private review events. No provider calls or scoring data."""

import json
from collections import defaultdict


def read_archived_review(payload, statements):
    """Attach each archived verdict to its exact claim, preserving legacy objection metadata."""
    indices = payload.get("claim_indices")
    if indices is None:
        indices = {str(i): cid for i, cid in enumerate(payload.get("claims", []), 1)}
    try:
        response = json.loads(payload.get("raw_output") or "{}")
    except (ValueError, TypeError):
        response = {}
    if not isinstance(response, dict):
        response = {}
    checks = response.get("checks")
    if not isinstance(checks, list):
        checks = payload.get("verdicts", [])
    bound = defaultdict(list)
    for check in checks:
        if not isinstance(check, dict):
            continue
        cid = indices.get(str(check.get("index")))
        if cid in statements:
            # Keep unknown labels and absent fields. The production boundary interprets them.
            bound[statements[cid]].append(dict(check))
    return dict(bound), response.get("joint_coverage") or []
