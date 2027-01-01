"""Check optional dependency contracts in the installed package metadata."""

from importlib.metadata import metadata

import pytest
from packaging.markers import default_environment
from packaging.requirements import Requirement


def _dependencies(extra, python_version):
    """Expand local extras without installing their optional dependencies."""
    package = metadata("hyperactive")
    requirements = [Requirement(req) for req in package.get_all("Requires-Dist", [])]
    environment = default_environment()
    environment.update(
        python_version=python_version, python_full_version=f"{python_version}.0"
    )
    pending = [extra]
    visited = set()
    dependencies = set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        environment["extra"] = current
        for requirement in requirements:
            if requirement.marker and not requirement.marker.evaluate(environment):
                continue
            if requirement.name == "hyperactive":
                pending.extend(requirement.extras)
            else:
                dependencies.add(requirement.name)
    return dependencies


def test_referenced_extras_exist():
    """Self-references must point to extras provided by the distribution."""
    package = metadata("hyperactive")
    extras = set(package.get_all("Provides-Extra", []))
    for value in package.get_all("Requires-Dist", []):
        requirement = Requirement(value)
        if requirement.name == "hyperactive":
            assert requirement.extras <= extras


@pytest.mark.parametrize("python_version", ["3.10", "3.11", "3.13", "3.14"])
def test_all_extras_includes_integrations(python_version):
    """Full installation includes integrations on supported Python versions."""
    dependencies = _dependencies("all-extras", python_version)
    assert {
        "scikit-learn",
        "skpro",
        "optuna",
        "cmaes",
        "lightning",
        "lightgbm",
    } <= dependencies
    assert ("sktime" in dependencies) == (python_version != "3.14")
