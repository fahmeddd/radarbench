"""Doctest checks for runnable docstring Examples in radarbench.metrics."""

from __future__ import annotations

import doctest

import pytest

from radarbench import metrics


@pytest.mark.parametrize("func", [metrics.match_detections, metrics.report], ids=lambda f: f.__name__)
def test_metrics_docstring_examples(func):
    finder = doctest.DocTestFinder()
    tests = finder.find(func)
    assert tests and any(t.examples for t in tests), f"{func.__name__} has no doctest examples"
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    for test in tests:
        res = runner.run(test)
        assert res.failed == 0, f"{func.__name__} doctest failed ({res.failed}/{res.attempted})"
