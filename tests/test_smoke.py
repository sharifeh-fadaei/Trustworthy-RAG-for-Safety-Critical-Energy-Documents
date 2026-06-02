"""Smoke test: confirms the package imports and tooling runs. Replaced in Phase 1."""

from energy_rag import __version__, package_name


def test_version_is_set() -> None:
    assert __version__ == "0.1.0"


def test_package_name() -> None:
    assert package_name() == "energy-rag-eval"
