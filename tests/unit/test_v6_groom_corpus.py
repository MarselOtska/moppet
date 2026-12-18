"""Goal 35 unit tests: 36 distinct clean-room groom geometries, zero duplicate collapse, and sealed-v4 seed guard."""
from __future__ import annotations

import numpy as np
import pytest

from moppet.hair.v6_groom_corpus import (
    V6_6_FACIAL_HAIR_STYLES,
    V6_36_DISTINCT_STYLES,
    _pairwise_rms_mm,
    audit_legacy_10k_and_v6_36_corpus,
    synthesize_v6_style_guides,
)


def test_v6_36_distinct_geometries_and_sealed_v4_guard() -> None:
    """Verify >=30 distinct scalp geometries + 6 facial styles, zero duplicates, and hard sealed-v4 band protection."""
    assert len(V6_36_DISTINCT_STYLES) == 36
    assert len(V6_6_FACIAL_HAIR_STYLES) == 6
    assert len({s.style_id for s in V6_36_DISTINCT_STYLES}) == 36

    with pytest.raises(ValueError, match="sealed-v4"):
        synthesize_v6_style_guides(V6_36_DISTINCT_STYLES[0], seed=1_200_005)

    rep = audit_legacy_10k_and_v6_36_corpus()
    v6 = rep["v6_36_distinct_geometries_audit"]
    assert v6["zero_duplicate_geometries"] is True
    assert v6["min_pairwise_geometric_separation_mm"] > 2.0
    assert v6["color_only_variants_counted"] == 0
    assert rep["rights_and_provenance"]["external_commissioned_artist_grooms_received"] == 0


def test_pairwise_rms_mm_blocked_matches_unblocked_exact() -> None:
    """Regression for issue #3: blocked pairwise RMS matches full broadcast byte-for-byte without mutating input."""
    rng = np.random.default_rng(35)
    for n in (1, 3, 4, 5, 17):
        x = rng.normal(0.0, 0.05, size=(n, 96)).astype(np.float32)
        if n >= 3:
            x[1] = x[0]  # include duplicate row
        snap = x.copy()
        got = _pairwise_rms_mm(x, block_rows=4)
        ref = np.sqrt(np.maximum(((x[:, None, :] - x[None, :, :]) ** 2).mean(axis=-1), 0.0)) * 1000.0
        assert x.tobytes() == snap.tobytes()
        assert got.dtype == ref.dtype and got.shape == (n, n)
        assert got.tobytes() == ref.tobytes()
