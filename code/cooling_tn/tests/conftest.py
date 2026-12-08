"""Slow tests (marker ``slow``) run only with ``pytest --runslow`` (pixi run test-slow)."""

import pytest


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long statistical tests (minutes); run with --runslow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow test: run with --runslow (pixi run test-slow)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
