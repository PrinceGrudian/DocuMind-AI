"""Extraction of searchable text from supported document formats."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import PureWindowsPath

from pypdf import PdfReader
from pypdf.errors import EmptyFileError, FileNotDecryptedError, PdfReadError


class UnsupportedFileTypeError(ValueError):
    """Raised when an upload is not a PDF or TXT file."""


class InvalidDocumentError(ValueError):
    """Raised when a supported file cannot provide readable text."""


@dataclass(frozen=True)
class DocumentPage:
    """Extracted text and its one-based source page number."""

    page_number: int
    text: str


def extract_document_pages(filename: str, content: bytes) -> list[DocumentPage]:
    """Extract non-empty page text from a PDF or UTF-8 text file."""
    suffix = PureWindowsPath(filename).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise UnsupportedFileTypeError("Only PDF and TXT documents are supported")
    if not content:
        raise InvalidDocumentError("The uploaded file is empty")

    if suffix == ".txt":
        try:
            text = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise InvalidDocumentError(
                "TXT documents must use UTF-8 encoding"
            ) from exc
        if not text:
            raise InvalidDocumentError("The document contains no text")
        return [DocumentPage(page_number=1, text=text)]

    try:
        reader = PdfReader(BytesIO(content), strict=True)
        if reader.is_encrypted and not reader.decrypt(""):
            raise InvalidDocumentError("Password-protected PDFs are not supported")
        pages = [
            DocumentPage(page_number=index, text=(page.extract_text() or "").strip())
            for index, page in enumerate(reader.pages, start=1)
        ]
    except InvalidDocumentError:
        raise
    except (EmptyFileError, FileNotDecryptedError, PdfReadError, ValueError) as exc:
        raise InvalidDocumentError("The PDF is corrupted or unreadable") from exc

    if not any(page.text for page in pages):
        raise InvalidDocumentError(
            "The PDF contains no extractable text; scanned PDFs are not supported"
        )
    return pages
