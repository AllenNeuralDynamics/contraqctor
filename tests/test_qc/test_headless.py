"""QC must run headless: no module in ``contraqctor.qc`` may import ``matplotlib.pyplot``."""

import ast
import pathlib

import contraqctor.qc

QC_ROOT = pathlib.Path(contraqctor.qc.__file__).parent


def _imports_pyplot(path: pathlib.Path) -> bool:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import) and any(alias.name == "matplotlib.pyplot" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom):
            if node.module == "matplotlib.pyplot":
                return True
            if node.module == "matplotlib" and any(alias.name == "pyplot" for alias in node.names):
                return True
    return False


def test_qc_does_not_import_pyplot():
    offenders = [str(path.relative_to(QC_ROOT)) for path in QC_ROOT.rglob("*.py") if _imports_pyplot(path)]
    assert not offenders, f"Build figures with matplotlib.figure.Figure, not pyplot: {offenders}"
