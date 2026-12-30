"""requirements.txt declares what the application imports, and the Colab notebook installs that file."""

import ast
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
# Import name -> package name, where they differ.
PACKAGES = {"PIL": "pillow", "argon2": "argon2-cffi", "dotenv": "python-dotenv"}
# Always installed by a declared package: FastAPI needs the first two, RapidOCR and ChromaDB need numpy.
TRANSITIVE = {"pydantic", "starlette", "numpy"}


def declared() -> set[str]:
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return {re.split(r"[\[<>=~! ;]", line)[0].lower() for line in lines if line.strip() and not line.startswith("#")}


def imported() -> set[str]:
    names = set()
    for path in [ROOT / "config.py", *(ROOT / "backend").rglob("*.py"), *(ROOT / "deployment").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module.split(".")[0])
    return names - set(sys.stdlib_module_names) - {"backend", "config", "deployment"}


class RequirementsTests(unittest.TestCase):
    def test_every_imported_package_is_declared(self):
        packages = {PACKAGES.get(name, name.replace("_", "-")).lower() for name in imported() - TRANSITIVE}
        self.assertEqual(packages - declared(), set())

    def test_packages_used_without_an_import_stay_declared(self):
        # The web server, form uploads (FastAPI), the vector database and the OCR engine's runtime.
        self.assertLessEqual({"uvicorn", "python-multipart", "chromadb", "onnxruntime"}, declared())

    def test_the_notebook_installs_requirements_txt(self):
        notebook = json.loads((ROOT / "AI_Tutor_Colab.ipynb").read_text(encoding="utf-8"))
        [cell] = [c for c in notebook["cells"] if c.get("id") == "d9adf282"]
        source = "".join(cell["source"])
        self.assertIn('requirements = Path(PROJECT_ROOT) / "requirements.txt"', source)
        self.assertIn('[sys.executable, "-m", "pip", "install", "-r", str(requirements)]', source)

    def test_development_requirements_build_on_the_runtime_ones(self):
        lines = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()
        self.assertIn("-r requirements.txt", lines)
        self.assertIn("pytest", lines)


if __name__ == "__main__":
    unittest.main()
