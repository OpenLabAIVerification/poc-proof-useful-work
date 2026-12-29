import importlib.util

NEEDS_PEARL = [
    "test_pearl_backend.py",
    "test_pearl_build.py",
    "test_pearl_l3.py",
    "test_verifier_negative.py",
]
HAS_PEARL = importlib.util.find_spec("pearl_gemm") is not None

# Without the Pearl build (CI, laptops) only the tests that import no Pearl module can run.
collect_ignore = [] if HAS_PEARL else NEEDS_PEARL


def pytest_report_header(config):
    return None if HAS_PEARL else f"Pearl is not built, not collected: {', '.join(NEEDS_PEARL)}"
