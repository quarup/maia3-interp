"""The concept notebooks write out some classes and functions that later notebooks import from
maia3_interp. These tests keep the two copies identical and the notebooks well formed."""

import ast
import inspect
import json
import textwrap
from pathlib import Path

import pytest

import maia3_interp as lib

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks" / "concepts"
SHARED = [                                   # (notebook prefix, name defined in the notebook and in the library)
    ("1_", "fit_probes"),
    ("4_", "SAE"), ("4_", "train_sae"),
    ("5_", "Transcoder"), ("5_", "train_transcoder"),
    ("11_", "MoveProbe"), ("11_", "fit_move_probe"),
]


def _code(prefix):
    path = next(NOTEBOOKS.glob(f"{prefix}*.ipynb"))
    nb = json.loads(path.read_text())
    return [("".join(c["source"]), c) for c in nb["cells"] if c["cell_type"] == "code"]


def _definition(prefix, name):
    for source, _ in _code(prefix):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
                return node
    raise AssertionError(f"{name} is not defined in notebook {prefix}*")


@pytest.mark.parametrize("prefix,name", SHARED)
def test_notebook_and_library_agree(prefix, name):
    in_library = ast.parse(textwrap.dedent(inspect.getsource(getattr(lib, name)))).body[0]
    assert ast.dump(_definition(prefix, name)) == ast.dump(in_library), \
        f"{name} differs between notebook {prefix}* and maia3_interp: change both"


def test_notebooks_are_clean():
    paths = sorted(NOTEBOOKS.glob("*.ipynb"))
    assert len(paths) >= 9
    for path in paths:
        nb = json.loads(path.read_text())
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert "IN_COLAB" in "".join(code[0]["source"]) and not code[0]["outputs"], f"{path.name}: clear the setup cell's output"
        for c in code:
            ast.parse("".join(c["source"]))                                     # every cell is valid Python
            for o in c.get("outputs", []):
                assert o.get("output_type") != "error", f"{path.name} was saved with an error"
                assert "/Users/" not in json.dumps(o), f"{path.name}: an output contains a local path"
