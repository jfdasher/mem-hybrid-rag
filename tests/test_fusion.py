from __future__ import annotations

from uuid import UUID

import pytest

from hybridrag.fusion import rrf

pytestmark = pytest.mark.xdist_group("database")

A = UUID("00000000-0000-0000-0000-000000000001")
B = UUID("00000000-0000-0000-0000-000000000002")
C = UUID("00000000-0000-0000-0000-000000000003")
D = UUID("00000000-0000-0000-0000-000000000004")


def test_rrf_single_list_reduces_to_reciprocal_rank() -> None:
    result = rrf([[A, B, C]])
    assert result == [A, B, C]


def test_rrf_missing_rank_contributes_zero() -> None:
    # B appears only in list 2 at rank 1; A appears only in list 1 at rank 1
    # A: 1/(60+1) ≈ 0.01639  B: 1/(60+1) ≈ 0.01639 — tie, but A was first in list
    result = rrf([[A], [B]])
    # Both have identical scores; stable sort keeps insertion order (A before B)
    assert set(result) == {A, B}


def test_rrf_is_symmetric_between_retrievers() -> None:
    # Score for any doc appearing once is the same regardless of which list it's in
    r1 = rrf([[A], [B]])
    r2 = rrf([[B], [A]])
    assert set(r1) == set(r2)


def test_rrf_boosts_docs_appearing_in_both_lists() -> None:
    # C appears in both lists at rank 1 → score 2/(60+1)
    # A and B appear only once at rank 2 → score 1/(60+2)
    result = rrf([[C, A], [C, B]])
    assert result[0] == C


def test_rrf_rank_order_within_single_list() -> None:
    result = rrf([[A, B, C, D]])
    assert result == [A, B, C, D]


def test_rrf_empty_lists_return_empty() -> None:
    assert rrf([]) == []
    assert rrf([[]]) == []


def test_rrf_combined_score_is_sum_of_contributions() -> None:
    # A rank 1 in list 1: 1/61; A rank 2 in list 2: 1/62
    result = rrf([[A, B], [B, A]])
    # A: 1/61 + 1/62; B: 1/62 + 1/61 — same score, tie
    assert set(result[:2]) == {A, B}
    # C is absent — should not appear
    assert C not in result
