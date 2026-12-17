"""Prove that the native solver lock check fails on the releases the adapter refuses."""

from __future__ import annotations

import contextlib
import io
import unittest
from unittest import mock

import check_native_solver_lock
from check_native_solver_lock import ADAPTER, LOCK, check, main, qualified

ADAPTER_SOURCE = 'QUALIFIED_CVXPY = ("1.9.2", "1.9.4")\nQUALIFIED_MOSEK_API = (11, 2)\n'


def lock(**versions: str) -> str:
    """Return a minimal uv lock pinning the given package versions."""
    packages = [f'[[package]]\nname = "{name}"\nversion = "{version}"\n'
                for name, version in versions.items()]
    return "version = 1\n\n" + "\n".join(packages)


class NativeSolverLockTests(unittest.TestCase):
    """Exercise synthetic locks and the repository's own lock and adapter."""

    def test_repository_lock_is_qualified(self) -> None:
        """The committed lock pins releases the committed adapter accepts."""
        self.assertEqual(
            check(LOCK.read_text(encoding="utf-8"), ADAPTER.read_text(encoding="utf-8")), [])

    def test_qualified_releases_pass(self) -> None:
        """Each qualified CVXPY release passes with a MOSEK 11.2 patch release."""
        for version in ("1.9.2", "1.9.4"):
            self.assertEqual(check(lock(cvxpy=version, mosek="11.2.10"), ADAPTER_SOURCE), [])

    def test_unqualified_cvxpy_fails(self) -> None:
        """A neighbouring CVXPY release is refused until it is qualified."""
        for version in ("1.9.3", "1.9.5", "1.10.0"):
            problems = check(lock(cvxpy=version, mosek="11.2.10"), ADAPTER_SOURCE)
            self.assertEqual(len(problems), 1)
            self.assertIn(f"cvxpy {version}", problems[0])

    def test_other_mosek_api_fails(self) -> None:
        """A MOSEK minor or major release changes the API the adapter calls."""
        for version in ("11.3.0", "12.0.1", "1.12.0"):
            problems = check(lock(cvxpy="1.9.4", mosek=version), ADAPTER_SOURCE)
            self.assertEqual(len(problems), 1)
            self.assertIn(f"mosek {version}", problems[0])

    def test_missing_packages_fail(self) -> None:
        """A lock without either solver package cannot be qualified."""
        self.assertEqual(len(check(lock(numpy="2.3.0"), ADAPTER_SOURCE)), 2)

    def test_adapter_without_constants_fails(self) -> None:
        """Renaming a constant cannot silently disable the check."""
        with self.assertRaisesRegex(ValueError, "QUALIFIED_MOSEK_API"):
            qualified('QUALIFIED_CVXPY = ("1.9.2",)\n')
        self.assertEqual(qualified(ADAPTER_SOURCE)["QUALIFIED_MOSEK_API"], (11, 2))

    def test_main_reports_status(self) -> None:
        """The command exits 1 with one error line per refused release."""
        stderr = io.StringIO()
        bad = lock(cvxpy="1.9.5", mosek="12.0.0")
        with mock.patch.object(check_native_solver_lock.Path, "read_text",
                               side_effect=[bad, ADAPTER_SOURCE]), \
                contextlib.redirect_stderr(stderr):
            self.assertEqual(main(), 1)
        self.assertEqual(stderr.getvalue().count("ERROR:"), 2)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(), 0)


if __name__ == "__main__":
    unittest.main()
