"""DeepTrace processing modules.

Each module is a placeholder for a later phase:

* :mod:`modules.pdf_reader` – validate PDFs and extract their page text (Phase 2).
* :mod:`modules.text_processor` – clean and chunk extracted text (Phase 3).
* :mod:`modules.qa_engine` – answer questions from document chunks (Phase 3).
* :mod:`modules.evidence` – select and format supporting passages (Phase 3).
"""

__all__ = ["pdf_reader", "text_processor", "qa_engine", "evidence"]
