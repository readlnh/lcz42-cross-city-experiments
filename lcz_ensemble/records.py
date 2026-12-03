"""Recipe records with content IDs for associating runs and checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

from lcz_ensemble.protocol import canonical_json_sha256


def read_record(path, field):
    payload = json.loads(Path(path).read_text())
    payload.pop(field, None)
    actual = canonical_json_sha256(payload)

    payload[field] = actual
    return payload


def record_with_id(payload, field):
    result = dict(payload)
    result[field] = canonical_json_sha256(payload)
    return result
