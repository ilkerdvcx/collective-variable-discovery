"""Execute reviewed notebooks in fresh kernels without saving outputs."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    for name in ("01_landscape", "02_projection"):
        book = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.get("outputs") or cell.get("execution_count") is not None:
                raise ValueError("Clear outputs before committing")
        NotebookClient(book, timeout=120, kernel_name="python3").execute()
        outputs = [item for cell in book.cells for item in cell.get("outputs", [])]
        if any(item.output_type == "error" for item in outputs):
            raise RuntimeError(name)
        for mime in ("image/png", "application/vnd.jupyter.widget-view+json"):
            if not any(mime in item.get("data", {}) for item in outputs):
                raise RuntimeError(f"{name} missing {mime}")
        print(name, "passed")


if __name__ == "__main__":
    main()
