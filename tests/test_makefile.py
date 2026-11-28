"""Regression tests for Makefile targets and build/test recipes."""

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MAKEFILE_PATH = REPO_ROOT / "Makefile"


def _parse_targets(makefile_text: str) -> dict[str, tuple[list[str], list[str]]]:
    """Parse Makefile targets into {name: (prerequisites, recipe_lines)}."""
    targets: dict[str, tuple[list[str], list[str]]] = {}
    current_target: str | None = None
    for line in makefile_text.splitlines():
        if not line or line.lstrip().startswith("#"):
            if not line:
                current_target = None
            continue
        if line.startswith("\t"):
            if current_target is not None:
                targets[current_target][1].append(line.lstrip("\t"))
            continue
        match = re.match(r"^([A-Za-z0-9_.-]+)\s*:\s*(.*)$", line)
        if match:
            name = match.group(1)
            prereqs = match.group(2).split()
            targets[name] = (prereqs, [])
            current_target = name
        else:
            current_target = None
    return targets


class TestMakefileTargets(unittest.TestCase):
    """Verify Makefile targets satisfy issue #244 requirements."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load and parse the repository Makefile."""
        cls.makefile_text = MAKEFILE_PATH.read_text(encoding="utf-8")
        cls.targets = _parse_targets(cls.makefile_text)

    def test_clean_includes_clean_progress_board(self) -> None:
        """Verify clean target includes clean-progress_board."""
        prereqs, _ = self.targets["clean"]
        self.assertIn("clean-progress_board", prereqs)

    def test_test_extensive_avoids_duplicate_test_local(self) -> None:
        """Verify test-extensive does not redundantly include test-local."""
        test_prereqs, _ = self.targets["test"]
        extensive_prereqs, _ = self.targets["test-extensive"]
        self.assertIn("test-local", test_prereqs)
        self.assertIn("test", extensive_prereqs)
        self.assertNotIn("test-local", extensive_prereqs)

    def test_test_pytest_and_src_have_no_trailing_continuation(self) -> None:
        """Verify single-command pytest targets have no trailing continuation."""
        for target_name in ("test-pytest", "test-src"):
            _, recipe = self.targets[target_name]
            self.assertTrue(recipe, f"Expected recipe for {target_name}")
            self.assertFalse(
                recipe[-1].rstrip().endswith("; \\"),
                f"{target_name} recipe ends with unnecessary '; \\'",
            )

    def test_install_no_extras_for_test_omits_extras(self) -> None:
        """Verify install-no-extras-for-test installs without [test] extra."""
        _, recipe = self.targets["install-no-extras-for-test"]
        self.assertEqual(
            recipe,
            ["python -m pip install --no-cache-dir ."],
        )

    def test_release_depends_on_build_or_dist(self) -> None:
        """Verify release target declares build or dist prerequisite."""
        prereqs, _ = self.targets["release"]
        self.assertTrue(
            "build" in prereqs or "dist" in prereqs,
            f"release prerequisites {prereqs} omit build/dist",
        )

    def test_test_search_space_runs_100_iterations(self) -> None:
        """Verify test-search_space executes exactly 100 iterations."""
        _, recipe = self.targets["test-search_space"]
        joined = "\n".join(recipe)
        self.assertNotRegex(joined, r"i=0;.*-le\s+100")
        self.assertRegex(joined, r"(i=0;.*-lt\s+100|i=1;.*-le\s+100)")


if __name__ == "__main__":
    unittest.main()
