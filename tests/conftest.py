"""Shared fixtures for the test suite.

reference_render: the Python reference render of a .tune source, computed
once per session. The example programs are rendered by test_examples.py,
test_codegen.py and test_mlir_v2_parity.py; the full Kangal Irandal song
alone takes about 25 s per render, so each source is rendered once and the
read-only buffer is shared. render_program does not change its input, so
the backends still get a freshly compiled program of their own.
"""
import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture(scope="session")
def reference_render():
    from parser import parse
    from semantic import analyze
    import reference as ref

    cache = {}

    def render(src):
        key = hashlib.sha1(src.encode()).hexdigest()
        if key not in cache:
            buf = ref.render_program(analyze(parse(src)))
            buf.setflags(write=False)
            cache[key] = buf
        return cache[key]

    return render
