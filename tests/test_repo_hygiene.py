"""Vérifications de cohérence du dépôt : dépendances, imports des notebooks,
module de figures importable."""
import ast
import glob
import importlib
import json
import os
import re
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def read_requirements():
    with open(os.path.join(ROOT, "requirements.txt")) as f:
        return [re.split(r"[<>=!~ ]", l.strip())[0].lower() for l in f if l.strip() and not l.startswith("#")]


def test_requirements_has_no_stdlib_module():
    stdlib = set(sys.stdlib_module_names)
    assert not [r for r in read_requirements() if r in stdlib]


def test_requirements_cover_direct_imports():
    reqs = set(read_requirements())
    assert {"flax", "pandas"} <= reqs


def notebook_src_imports():
    out = []
    for nb in sorted(glob.glob(os.path.join(ROOT, "notebook", "*", "*.ipynb"))):
        cells = json.load(open(nb))["cells"]
        for c in cells:
            if c["cell_type"] != "code":
                continue
            for line in "".join(c["source"]).splitlines():
                m = re.match(r"\s*from (src(?:\.\w+)*) import", line) or re.match(r"\s*import (src(?:\.\w+)*)", line)
                if m:
                    out.append((os.path.relpath(nb, ROOT), m.group(1)))
    return sorted(set(out))


def test_src_modules_importable():
    for mod in ["src.lanczos_krylov", "src.ener_landscape", "src.error_metrics",
                "src.MC_extrapol", "src.utils", "src.plot.plotlib"]:
        importlib.import_module(mod)


BROKEN = {"src.plot_VMC"}   # supprimé : les figures sont dans src/plot/


@pytest.mark.parametrize("nb,module", [x for x in notebook_src_imports() if x[1] not in BROKEN])
def test_notebook_imports_resolve(nb, module):
    importlib.import_module(module)


def test_notebooks_do_not_import_removed_module():
    assert not [x for x in notebook_src_imports() if x[1] in BROKEN]


def test_no_obvious_typo_in_notebooks():
    for nb in glob.glob(os.path.join(ROOT, "notebook", "*", "*.ipynb")):
        assert "nk.grapk" not in open(nb).read(), nb


def test_readme_has_no_leftover_assistant_text():
    readme = open(os.path.join(ROOT, "README.md")).read()
    assert "Voici une proposition" not in readme
    assert readme.count("## 🚀 Features") == 1
