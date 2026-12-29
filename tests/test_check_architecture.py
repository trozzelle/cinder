from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CHECKER = REPO_ROOT / "tools" / "check_architecture.py"


def run_checker(
    repo: pathlib.Path, *extra_args: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECKER), "--repo-root", str(repo), *extra_args],
        capture_output=True,
        text=True,
        check=False,
    )


def make_minimal_repo(tmp: pathlib.Path) -> pathlib.Path:
    (tmp / "AGENTS.md").write_text(
        "# Agents\nSee [ADR](docs/adr/0006.md).\n", encoding="utf-8"
    )
    (tmp / "CLAUDE.md").write_text("@AGENTS.md\n", encoding="utf-8")
    (tmp / "docs" / "adr").mkdir(parents=True)
    (tmp / "docs" / "adr" / "0006.md").write_text("# ADR 0006\n", encoding="utf-8")
    (tmp / "tools").mkdir()
    (tmp / "tools" / "loc_budget.json").write_text(
        json.dumps({"max_new_file_loc": 800, "files": {}}, indent=2) + "\n",
        encoding="utf-8",
    )
    (tmp / "src" / "base").mkdir(parents=True)
    (tmp / "src" / "formats").mkdir(parents=True)
    (tmp / "src" / "runtime").mkdir(parents=True)
    (tmp / "src" / "base" / "json.h").write_text("#pragma once\n", encoding="utf-8")
    return tmp


class CheckArchitectureTest(unittest.TestCase):
    def test_clean_repo_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            res = run_checker(repo)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

    def test_new_file_over_800_loc_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "src" / "base" / "big.cpp").write_text(
                "// line\n" * 801, encoding="utf-8"
            )
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("src/base/big.cpp", res.stderr)

    def test_ratchet_growth_fails_and_within_budget_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            f = repo / "src" / "base" / "legacy.cpp"
            f.write_text("// line\n" * 900, encoding="utf-8")
            (repo / "tools" / "loc_budget.json").write_text(
                json.dumps(
                    {"max_new_file_loc": 800, "files": {"src/base/legacy.cpp": 900}}
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(run_checker(repo).returncode, 0)
            f.write_text("// line\n" * 901, encoding="utf-8")
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("exceeds loc_budget", res.stderr)

    def test_upward_layer_include_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "src" / "runtime" / "sched.h").write_text(
                "#pragma once\n", encoding="utf-8"
            )
            (repo / "src" / "formats" / "bad.cpp").write_text(
                '#include "runtime/sched.h"\n', encoding="utf-8"
            )
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("layer violation", res.stderr)

    def test_cross_subsystem_internal_include_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "src" / "base" / "internal").mkdir()
            (repo / "src" / "base" / "internal" / "secret.h").write_text(
                "#pragma once\n", encoding="utf-8"
            )
            (repo / "src" / "formats" / "leak.cpp").write_text(
                '#include "base/internal/secret.h"\n', encoding="utf-8"
            )
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("private internal header", res.stderr)

    def test_zero_gpu_include_in_base_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "src" / "base" / "gpu.cpp").write_text(
                "#include <Metal/Metal.h>\n", encoding="utf-8"
            )
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("zero-GPU violation", res.stderr)

    def test_agents_md_budget_and_claude_stub(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "CLAUDE.md").write_text("missing import\n", encoding="utf-8")
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("CLAUDE.md", res.stderr)

            (repo / "CLAUDE.md").write_text("@AGENTS.md\n", encoding="utf-8")
            (repo / "AGENTS.md").write_text("x" * 16385, encoding="utf-8")
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("16384", res.stderr)

    def test_works_inside_worktree_under_superpowers_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wt = pathlib.Path(td) / ".superpowers" / "worktrees" / "wt1"
            wt.mkdir(parents=True)
            repo = make_minimal_repo(wt)
            (repo / "src" / "base" / "big.cpp").write_text(
                "// line\n" * 801, encoding="utf-8"
            )
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("src/base/big.cpp", res.stderr)


if __name__ == "__main__":
    unittest.main()
