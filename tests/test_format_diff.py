from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOL = REPO_ROOT / "tools" / "format_diff.py"
sys.path.insert(0, str(REPO_ROOT / "tools"))
import format_diff  # noqa: E402


def _find_clang_format() -> str | None:
    for cand in (
        "/opt/homebrew/opt/llvm@22/bin/clang-format",
        "/usr/local/opt/llvm@22/bin/clang-format",
        shutil.which("clang-format"),
    ):
        if cand and pathlib.Path(cand).is_file():
            return cand
    return None


class FormatDiffTest(unittest.TestCase):
    def test_matches_pathspecs(self) -> None:
        self.assertTrue(format_diff.matches_pathspecs("src/base/a.cpp", []))
        self.assertTrue(
            format_diff.matches_pathspecs(
                "src/base/a.cpp", ["apps", "src", ":(exclude)third_party"]
            )
        )
        # Sibling prefix boundary: "src" must not match "src_other/a.cpp"
        self.assertFalse(format_diff.matches_pathspecs("src_other/a.cpp", ["src"]))
        # Leading ./ normalization on both includes and excludes
        self.assertTrue(format_diff.matches_pathspecs("src/a.cpp", ["./src/"]))
        self.assertFalse(
            format_diff.matches_pathspecs(
                "third_party/foo.cpp", [".", ":(exclude)./third_party"]
            )
        )
        # :! and :^ exclude shorthands
        self.assertFalse(
            format_diff.matches_pathspecs("third_party/a.cpp", [".", ":!third_party"])
        )
        self.assertFalse(
            format_diff.matches_pathspecs("third_party/a.cpp", [".", ":^third_party"])
        )
        # Glob wildcards in includes and excludes
        self.assertTrue(format_diff.matches_pathspecs("src/base/a.cpp", ["src/*.cpp"]))
        self.assertFalse(format_diff.matches_pathspecs("src/base/a.h", ["src/*.cpp"]))
        self.assertFalse(
            format_diff.matches_pathspecs(
                "src/base/foo_gen.cpp", ["src", ":(exclude)*_gen.cpp"]
            )
        )

    def test_parse_changed_ranges_skips_deletions_and_filters_extensions(self) -> None:
        diff = (
            "diff --git a/engine/a.cpp b/src/base/a.cpp\n"
            "similarity index 98%\n"
            "rename from engine/a.cpp\n"
            "rename to src/base/a.cpp\n"
            "--- a/engine/a.cpp\n"
            "+++ b/src/base/a.cpp\n"
            "@@ -1 +1 @@\n"
            '-#include "json.h"\n'
            '+#include "base/json.h"\n'
            "@@ -10,2 +10,0 @@\n"
            "-// deleted\n"
            "-// deleted2\n"
            "@@ -20 +18,3 @@\n"
            "+int x = 1;\n"
            "+int y = 2;\n"
            "+int z = 3;\n"
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "+hello\n"
            "diff --git a/engine/gone.cpp b/engine/gone.cpp\n"
            "--- a/engine/gone.cpp\n"
            "+++ /dev/null\n"
            "@@ -1,5 +0,0 @@\n"
        )
        got = format_diff.parse_changed_ranges(diff, frozenset({"cpp", "h"}))
        self.assertEqual(got, {"src/base/a.cpp": [(1, 1), (18, 20)]})

    def test_rename_preserves_legacy_lines_and_checks_modified_lines(self) -> None:
        cf = _find_clang_format()
        if cf is None:
            self.skipTest("clang-format not installed")

        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td)
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=repo,
                check=True,
            )
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)

            (repo / ".clang-format").write_text(
                "BasedOnStyle: LLVM\nIndentWidth: 4\n", encoding="utf-8"
            )
            (repo / "engine").mkdir()
            # Deliberately unformatted legacy lines that must NOT be flagged on pure git mv
            legacy = (
                '#include "json.h"\n'
                "int   legacy_a(  int x ){return x+1;}\n"
                "int   legacy_b(  int x ){return x+2;}\n"
                "int   legacy_c(  int x ){return x+3;}\n"
                "int   legacy_d(  int x ){return x+4;}\n"
                "int   legacy_e(  int x ){return x+5;}\n"
                "int   legacy_f(  int x ){return x+6;}\n"
            )
            (repo / "engine" / "foo.cpp").write_text(legacy, encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)

            # Rename with 1 clean #include rewrite -> --check MUST pass (legacy lines untouched)
            (repo / "src" / "base").mkdir(parents=True)
            subprocess.run(
                ["git", "mv", "engine/foo.cpp", "src/base/foo.cpp"],
                cwd=repo,
                check=True,
            )
            moved = legacy.replace('#include "json.h"', '#include "base/json.h"')
            (repo / "src" / "base" / "foo.cpp").write_text(moved, encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    str(TOOL),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "HEAD",
                    "--clang-format",
                    cf,
                    "--check",
                    "--",
                    "src",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

            # Adding an unformatted new line inside the renamed file MUST fail --check
            (repo / "src" / "base" / "foo.cpp").write_text(
                moved + "int   bad_new(  int x ){return x+7;}\n", encoding="utf-8"
            )
            bad = subprocess.run(
                [
                    sys.executable,
                    str(TOOL),
                    "--repo-root",
                    str(repo),
                    "--base",
                    "HEAD",
                    "--clang-format",
                    cf,
                    "--check",
                    "--",
                    "src",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad.returncode, 1)
            self.assertIn("bad_new", bad.stdout)
            self.assertNotIn("legacy_a", bad.stdout)


if __name__ == "__main__":
    unittest.main()
