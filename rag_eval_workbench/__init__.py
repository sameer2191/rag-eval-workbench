"""Checkout shim for the src-layout package.

The implementation lives in ``src/rag_eval_workbench``. This shim keeps
``python -m rag_eval_workbench`` working from a fresh clone without requiring an
editable install first.
"""

from __future__ import annotations

from pathlib import Path


SRC_PACKAGE = Path(__file__).resolve().parents[1] / "src" / "rag_eval_workbench"
if SRC_PACKAGE.exists():
    __path__.insert(0, str(SRC_PACKAGE))

__version__ = "0.1.0"
