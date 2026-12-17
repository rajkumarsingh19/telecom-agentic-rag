"""Unit tests for deterministic text splitting and calculator safety."""
import pytest
from src.ingest import split_text
from src.tools import safe_calculate

def test_split_text_returns_content():
    chunks = split_text("alpha beta gamma delta", chunk_size=12, overlap=3)
    assert chunks
    assert "".join(chunks).replace(" ", "")  # chunks contain text

def test_split_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("hello", chunk_size=10, overlap=10)

def test_calculator_arithmetic():
    assert safe_calculate("(1250 * 0.08) + 25") == pytest.approx(125)

def test_calculator_rejects_python_execution():
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo unsafe')")
