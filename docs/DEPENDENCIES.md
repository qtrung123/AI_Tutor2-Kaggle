# Dependencies

- `requirements.txt`: what the application needs. The Colab notebook installs this file.
- `requirements-dev.txt`: the same, plus what the tests need.

Versions are deliberately not pinned beyond the existing ranges. The table records the versions the full
automated test suite passed with on 2026-12-30 (Windows, Python 3.13), so a later problem can be
compared with a known working set. In the development environment, one timing test failed under parallel
load and passed when repeated alone. "Clean install" is a new virtual environment created from
`requirements-dev.txt` that day; the same versions resolve for Linux with Python 3.12.
"Google Colab" lists what the notebook installed on 2026-12-31 (Python 3.13.18, T4 GPU). The application ran
with those versions, but the test suite was not run there.

| Package | Development environment | Clean install | Google Colab |
| --- | --- | --- | --- |
| `fastapi` | 0.138.1 | 0.170.4 | 0.168.1 |
| `httpx` | 0.28.1 | 0.29.0 | 0.29.0 |
| `uvicorn` | 0.49.0 | 0.58.0 | 0.58.0 |
| `python-multipart` | 0.0.32 | 0.0.37 | 0.0.34 |
| `langchain-core` | 1.4.8 | 1.9.8 | 1.9.5 |
| `langchain-text-splitters` | 1.1.2 | 1.2.0 | 1.2.0 |
| `langchain-community` | 0.4.2 | 0.4.2 | 0.4.2 |
| `langchain-ollama` | 1.1.0 | 1.2.0 | 1.2.0 |
| `langchain-chroma` | 1.1.0 | 1.2.0 | 1.2.0 |
| `chromadb` | 1.5.9 | 1.5.9 | 1.5.9 |
| `pypdf` | 6.14.2 | 7.4.2 | 7.4.2 |
| `pypdfium2` | 5.14.0 | 5.16.1 | 5.16.1 |
| `rapidocr` | 3.10.0 | 3.10.1 | 3.10.1 |
| `onnxruntime` | 1.27.0 | 1.32.0 | 1.32.0 |
| `pillow` | 12.2.0 | 13.0.0 | 13.0.0 |
| `python-dotenv` | 1.2.2 | 1.2.5 | 1.2.4 |
| `argon2-cffi` | 25.1.0 | 25.1.0 | 25.1.0 |
| `cryptography` | 50.0.1 | 51.0.1 | 51.0.1 |
| `psycopg` | 3.3.6 | 3.3.11 | 3.3.11 |
| `psycopg-pool` | 3.3.3 | 3.3.4 | 3.3.4 |
| `pytest` | 9.1.1 | 9.2.0 | 9.2.0 |

The umbrella `langchain` package is not needed: the code imports only `langchain-core`,
`langchain-text-splitters`, `langchain-community`, `langchain-ollama` and `langchain-chroma`.

To install exactly one of these versions, for example after an incompatible release:
`pip install "pypdf==6.14.2"`.
