"""Load selected repository notebook functions without running plots or experiments."""

import ast
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def notebook_functions(path, names, namespace):
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    definitions = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if not any(f"def {name}(" in source for name in names):
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                definitions[node.name] = node
    if definitions.keys() != set(names):
        raise ValueError(f"{path}: missing functions {set(names) - definitions.keys()}")
    exec(compile(ast.Module(body=list(definitions.values()), type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@lru_cache
def original_msa():
    return notebook_functions(
        ROOT / "notebooks/baseline.ipynb", ["compute_msa_score"], {"np": np}
    )["compute_msa_score"]


@lru_cache
def evaluation_functions():
    path = ROOT / "notebooks/evaluation.ipynb"
    if not path.is_file():
        path = ROOT / "evaluation.ipynb"
    return notebook_functions(
        path, ["ratio", "binary_counts", "metrics_from_counts", "slope_degrees"],
        {"np": np, "PIXEL_SIZE_M": 90.0},
    )
