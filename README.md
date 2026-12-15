Quote or Refuse is a scaffold for benchmarking evidence-grounded model drafts.
It checks whether drafts return three quoted claims or refuse when the supplied evidence cannot answer.
Run `ruff check .` and `pytest -q` offline; see `docs/DECISIONS.md` for the opt-in provider benchmark.
It does not ship a corpus, a retrieval pipeline, or measured timing defaults.
Licence: MIT (`LICENSE`).
