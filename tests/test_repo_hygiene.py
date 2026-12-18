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


@pytest.mark.xfail(strict=True, reason="requirements.txt liste 'json' (module standard) : `pip install -r` échoue.")
def test_requirements_has_no_stdlib_module():
    stdlib = set(sys.stdlib_module_names)
    assert not [r for r in read_requirements() if r in stdlib]


@pytest.mark.xfail(strict=True, reason="flax (lancoz_alpha_opt) et pandas (utils) sont importés mais absents de requirements.txt.")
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


BROKEN = {"src.plot_VMC"}   # n'existe plus (renommé src/plot_VMC_old.py, contenu déplacé dans src/plot/)


@pytest.mark.parametrize("nb,module", [x for x in notebook_src_imports() if x[1] not in BROKEN])
def test_notebook_imports_resolve(nb, module):
    importlib.import_module(module)


@pytest.mark.xfail(strict=True, reason="Notebooks 2D-*/2d-4x4-*.ipynb, kagome, triangulaire et 1D-frustrated/frustrated-krylov importent src.plot_VMC qui n'existe plus.")
def test_notebooks_do_not_import_removed_module():
    assert not [x for x in notebook_src_imports() if x[1] in BROKEN]


@pytest.mark.xfail(strict=True, reason="notebook/2D-kagome : `nk.grapk.Kagome()` (faute de frappe, et Kagome attend `extent`).")
def test_no_obvious_typo_in_notebooks():
    for nb in glob.glob(os.path.join(ROOT, "notebook", "*", "*.ipynb")):
        assert "nk.grapk" not in open(nb).read(), nb
