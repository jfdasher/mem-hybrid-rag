from __future__ import annotations

import logging
from pathlib import Path

import pytest

from hybridrag.parsers.pdf import EncryptedPDFError, parse

pytestmark = pytest.mark.xdist_group("database")

FIXTURES = Path(__file__).parent.parent / "fixtures" / "test_data"
SIMPLE_TEXT_PDF = FIXTURES / "simple_text.pdf"
BLANK_PDF = FIXTURES / "blank.pdf"
ENCRYPTED_PDF = FIXTURES / "encrypted.pdf"


def test_pdf_extracts_text_from_simple_pdf() -> None:
    result = parse(SIMPLE_TEXT_PDF)
    assert "Hello from PDF" in result


def test_pdf_handles_image_only_pdf_returns_empty_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="hybridrag.parsers.pdf"):
        result = parse(BLANK_PDF)
    assert result == ""
    assert caplog.records


def test_pdf_handles_encrypted_pdf_with_clear_error() -> None:
    with pytest.raises(EncryptedPDFError):
        parse(ENCRYPTED_PDF)
