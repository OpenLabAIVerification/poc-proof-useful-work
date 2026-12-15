import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: test requires the H100 GPU")
