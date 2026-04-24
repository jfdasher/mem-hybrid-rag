from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pypdf  # type: ignore[import-untyped]
import pytest

from hybridrag.parsers.pdf import EncryptedPDFError, parse

pytestmark = pytest.mark.xdist_group("database")


def test_pdf_extracts_text_from_simple_pdf() -> None:
    """PdfReader.pages[i].extract_text() is called and results are joined."""
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Hello from page one"

    mock_reader = MagicMock()
    mock_reader.is_encrypted = False
    mock_reader.pages = [mock_page]

    with patch("hybridrag.parsers.pdf.pypdf.PdfReader", return_value=mock_reader):
        result = parse(Path("fake.pdf"))

    assert "Hello from page one" in result


def test_pdf_handles_encrypted_pdf_with_clear_error() -> None:
    with patch("hybridrag.parsers.pdf.pypdf.PdfReader") as mock_cls:
        mock_cls.side_effect = pypdf.errors.FileNotDecryptedError("encrypted")
        with pytest.raises(EncryptedPDFError):
            parse(Path("secret.pdf"))


def test_pdf_handles_encrypted_flag_raises() -> None:
    mock_reader = MagicMock()
    mock_reader.is_encrypted = True

    with patch("hybridrag.parsers.pdf.pypdf.PdfReader", return_value=mock_reader):
        with pytest.raises(EncryptedPDFError):
            parse(Path("encrypted.pdf"))


def test_pdf_handles_image_only_pdf_returns_empty_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_page = MagicMock()
    mock_page.extract_text.return_value = ""

    mock_reader = MagicMock()
    mock_reader.is_encrypted = False
    mock_reader.pages = [mock_page, mock_page]

    import logging

    with patch("hybridrag.parsers.pdf.pypdf.PdfReader", return_value=mock_reader):
        with caplog.at_level(logging.WARNING, logger="hybridrag.parsers.pdf"):
            result = parse(Path("image_only.pdf"))

    assert result == ""
    assert caplog.records, "Expected a warning log for image-only PDF"
