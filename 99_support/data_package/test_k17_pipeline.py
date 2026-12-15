# -*- coding: utf-8 -*-
"""Execution harness: run the pipeline as a pytest test and log everything.

Why this file exists
--------------------
This session has no working shell tool (``pwsh.exe`` missing, ``powershell.exe``
times out, the terminal launchers are blocked), so the only remaining way to
actually *run* the pipeline from inside the editor is the test runner, which
spawns a real ``pytest`` subprocess in the selected interpreter.

pytest captures stdout, so every step tees its output into ``work/*.log`` and the
test asserts only on the exit status.  The logs are the evidence; this file is
not part of the analysis and can be deleted once the figures exist.

Run one stage at a time::

    pytest test_k17_pipeline.py::test_step1 -q
    pytest test_k17_pipeline.py::test_step2 -q
    pytest test_k17_pipeline.py::test_step3 -q
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work")
PY = sys.executable


def _run(script: str, extra: list[str], log: str, timeout: int = 7200) -> int:
    os.makedirs(WORK, exist_ok=True)
    path = os.path.join(WORK, log)
    with open(path, "w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"$ {PY} {script} {' '.join(extra)}\n")
        fh.flush()
        rc = subprocess.call([PY, os.path.join(HERE, script), *extra],
                             cwd=HERE, stdout=fh, stderr=subprocess.STDOUT,
                             timeout=timeout)
        fh.write(f"\n[exit code {rc}]\n")
    print(f"--- {script} -> exit {rc}, log {path}")
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        print(fh.read())
    return rc


def test_step1():
    rc = _run("step1_build_windows.py", [], "pytest_step1.log")
    assert rc == 0, "step1 failed; see work/pytest_step1.log"


def test_step2():
    rc = _run("step2_run_chain.py", ["--mask-scale", "2"], "pytest_step2.log")
    assert rc == 0, "step2 failed; see work/pytest_step2.log"


def test_step3():
    rc = _run("step3_make_figures.py", [], "pytest_step3.log")
    assert rc == 0, "step3 failed; see work/pytest_step3.log"


def test_probe():
    """Cheap import check: does the package even reach the chain?"""
    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "import k17_common as K;"
        "print('DELIVERY', K.DELIVERY);"
        "print('SRC_CSV exists', __import__('os').path.exists(K.SRC_CSV));"
        "K.ensure_dirs();"
        "print('dirs ok')" % HERE
    )
    path = os.path.join(WORK, "pytest_probe.log")
    os.makedirs(WORK, exist_ok=True)
    with open(path, "w", encoding="utf-8", errors="replace") as fh:
        rc = subprocess.call([PY, "-c", code], cwd=HERE, stdout=fh,
                             stderr=subprocess.STDOUT, timeout=300)
        fh.write(f"\n[exit code {rc}]\n")
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        print(fh.read())
    assert rc == 0
