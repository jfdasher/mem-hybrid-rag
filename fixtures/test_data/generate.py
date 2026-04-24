#!/usr/bin/env python3
"""Generate static PDF test fixtures. Run once; commit the output files."""
from __future__ import annotations

from pathlib import Path

import pypdf

HERE = Path(__file__).parent


def _blank() -> Path:
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    out = HERE / "blank.pdf"
    with open(out, "wb") as f:
        writer.write(f)
    return out


def _encrypted() -> Path:
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("hunter2")
    out = HERE / "encrypted.pdf"
    with open(out, "wb") as f:
        writer.write(f)
    return out


def _simple_text() -> Path:
    """Minimal valid PDF-1.4 with one text line, built from raw bytes."""
    # Construct objects first so we can compute exact byte offsets for xref.
    obj1 = b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    obj2 = b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
    obj3 = (
        b"3 0 obj\n"
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]\n"
        b"   /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\n"
        b"endobj\n"
    )
    stream_data = b"BT /F1 12 Tf 100 700 Td (Hello from PDF) Tj ET\n"
    obj4 = (
        b"4 0 obj\n"
        b"<< /Length " + str(len(stream_data)).encode() + b" >>\n"
        b"stream\n" + stream_data + b"endstream\nendobj\n"
    )
    obj5 = (
        b"5 0 obj\n"
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
        b"endobj\n"
    )

    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = b""
    for obj in (obj1, obj2, obj3, obj4, obj5):
        offsets.append(len(header) + len(body))
        body += obj

    xref_offset = len(header) + len(body)
    xref = b"xref\n0 6\n"
    xref += b"0000000000 65535 f \n"
    for off in offsets:
        xref += f"{off:010d} 00000 n \n".encode()

    trailer = (
        b"trailer\n<< /Size 6 /Root 1 0 R >>\n"
        b"startxref\n" + str(xref_offset).encode() + b"\n%%EOF\n"
    )

    out = HERE / "simple_text.pdf"
    out.write_bytes(header + body + xref + trailer)
    return out


if __name__ == "__main__":
    for path in (_blank(), _encrypted(), _simple_text()):
        print(f"wrote {path.name}  ({path.stat().st_size} bytes)")
