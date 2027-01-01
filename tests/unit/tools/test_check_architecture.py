from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
CHECKER = REPO_ROOT / "tools" / "check_architecture.py"


def run_checker(
    repo: pathlib.Path, *extra_args: str, cwd: pathlib.Path | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECKER), "--repo-root", str(repo), *extra_args],
        cwd=cwd,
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
            (repo / "src" / "formats" / "internal").mkdir()
            (repo / "src" / "formats" / "internal" / "priv.h").write_text(
                "#pragma once\n", encoding="utf-8"
            )
            (repo / "src" / "formats" / "ok.cpp").write_text(
                '#include "base/json.h"\n#include "formats/internal/priv.h"\n',
                encoding="utf-8",
            )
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

    def test_ratchet_growth_and_tight_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            f = repo / "src" / "base" / "legacy.cpp"
            f.write_text("// line\n" * 900, encoding="utf-8")
            (repo / "tools" / "loc_budget.json").write_text(
                json.dumps(
                    {
                        "max_new_file_loc": 800,
                        "files": {
                            "src/base/legacy.cpp": 900,
                            "src/base/deleted.cpp": 950,
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            # Non-strict mode passes with warning for stale deleted entry
            res = run_checker(repo)
            self.assertEqual(res.returncode, 0)
            self.assertIn("no longer exists", res.stderr)
            # Strict mode fails on stale entry
            self.assertNotEqual(run_checker(repo, "--check-budget-tight").returncode, 0)

            # Shrinking by >= 50 lines triggers tighten warning
            f.write_text("// line\n" * 840, encoding="utf-8")
            res = run_checker(repo, "--check-budget-tight")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("tighten", res.stderr)

            # Shrinking <= 800 triggers removal warning
            f.write_text("// line\n" * 700, encoding="utf-8")
            res = run_checker(repo, "--check-budget-tight")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("remove from tools/loc_budget.json", res.stderr)

            # Growing past budget fails immediately
            f.write_text("// line\n" * 901, encoding="utf-8")
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("exceeds loc_budget", res.stderr)

    def test_generate_budget_and_malformed_json_and_tampered_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "tools" / "loc_budget.json").unlink()
            (repo / "tools").rmdir()
            (repo / "src" / "base" / "big.cu").write_text(
                "// line\n" * 850, encoding="utf-8"
            )
            gen = run_checker(repo, "--generate-budget")
            self.assertEqual(gen.returncode, 0, gen.stderr)
            self.assertEqual(run_checker(repo, "--check-budget-tight").returncode, 0)

            # Malformed JSON and invalid UTF-8 bytes return exit 1 cleanly
            (repo / "tools" / "loc_budget.json").write_text(
                "{bad json", encoding="utf-8"
            )
            res = run_checker(repo)
            self.assertEqual(res.returncode, 1)
            self.assertIn("invalid tools/loc_budget.json", res.stderr)

            (repo / "tools" / "loc_budget.json").write_bytes(b"\xff\xfe\x00")
            res = run_checker(repo)
            self.assertEqual(res.returncode, 1)
            self.assertIn("invalid tools/loc_budget.json", res.stderr)

            # Tampered max_new_file_loc rejected
            (repo / "tools" / "loc_budget.json").write_text(
                json.dumps({"max_new_file_loc": 2000, "files": {}}), encoding="utf-8"
            )
            res = run_checker(repo)
            self.assertEqual(res.returncode, 1)
            self.assertIn("max_new_file_loc must equal 800", res.stderr)

    def test_upward_relative_angle_and_undeclared_src_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "src" / "runtime" / "sched.h").write_text(
                "#pragma once\n", encoding="utf-8"
            )
            (repo / "src" / "formats" / "bad.cpp").write_text(
                '#include "runtime/sched.h"\n'
                '#include "../runtime/sched.h"\n'
                '#include "./local.h"\n',
                encoding="utf-8",
            )
            (repo / "src" / "formats" / "bad_angle.cpp").write_text(
                "#include <runtime/sched.h>\n"
                "#include <formats/../runtime/sched.h>\n"
                "#include <../runtime/sched.h>\n",
                encoding="utf-8",
            )
            (repo / "src" / "stray.cpp").write_text("int x = 0;\n", encoding="utf-8")
            (repo / "src" / "misc").mkdir()
            (repo / "src" / "misc" / "a.cpp").write_text(
                "int y = 0;\n", encoding="utf-8"
            )

            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("bad.cpp: layer violation", res.stderr)
            self.assertIn("bad_angle.cpp: layer violation", res.stderr)
            self.assertIn("relative include '../runtime/sched.h'", res.stderr)
            self.assertIn("relative include 'formats/../runtime/sched.h'", res.stderr)
            self.assertIn("relative include './local.h'", res.stderr)
            self.assertIn("stray source file directly under src/", res.stderr)
            self.assertIn("undeclared src/misc/ subsystem", res.stderr)

    def test_cross_subsystem_and_two_level_internal_and_backend_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "src" / "base" / "internal").mkdir()
            (repo / "src" / "base" / "internal" / "secret.h").write_text(
                "#pragma once\n", encoding="utf-8"
            )
            (repo / "src" / "formats" / "leak.cpp").write_text(
                '#include "base/internal/secret.h"\n', encoding="utf-8"
            )
            for d in (
                "src/backend/common",
                "src/backend/cpu",
                "src/backend/metal/internal",
                "src/modalities/vision",
                "src/modalities/tts/internal",
            ):
                (repo / d).mkdir(parents=True)
            (repo / "src" / "backend" / "common" / "bad.cpp").write_text(
                '#include "backend/metal/runtime.h"\n', encoding="utf-8"
            )
            (repo / "src" / "backend" / "cpu" / "bad.cpp").write_text(
                '#include "backend/metal/internal/impl.h"\n', encoding="utf-8"
            )
            (repo / "src" / "modalities" / "vision" / "bad.cpp").write_text(
                '#include "modalities/tts/internal/priv.h"\n', encoding="utf-8"
            )
            (repo / "src" / "backend" / "stray.cpp").write_text(
                "int x = 0;\n", encoding="utf-8"
            )
            (repo / "src" / "backend" / "unknown").mkdir()
            (repo / "src" / "backend" / "unknown" / "u.cpp").write_text(
                "int y = 0;\n", encoding="utf-8"
            )
            (repo / "src" / "modalities" / "stray.cpp").write_text(
                "int z = 0;\n", encoding="utf-8"
            )
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("base/internal/secret.h", res.stderr)
            self.assertIn("backend/common cannot include backend/metal", res.stderr)
            self.assertIn("backend/metal/internal/impl.h", res.stderr)
            self.assertIn("modalities/tts/internal/priv.h", res.stderr)
            self.assertIn("stray source file directly under src/backend/", res.stderr)
            self.assertIn("undeclared src/backend/unknown/ subpackage", res.stderr)
            self.assertIn(
                "stray source file directly under src/modalities/", res.stderr
            )

    def test_zero_gpu_includes_objc_cli_and_comment_stripping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "src" / "cli").mkdir()
            # Commented/raw-string includes should NOT false-positive
            (repo / "src" / "base" / "ok.cpp").write_text(
                '/* #include <Metal/Metal.h> */\nconst char* s = R"(#include "runtime/sched.h")";\n',
                encoding="utf-8",
            )
            self.assertEqual(run_checker(repo).returncode, 0)

            # String literal containing "/*" and C++14 digit separator must NOT blind later includes
            (repo / "src" / "base" / "gpu.cpp").write_text(
                'const char* mime = "audio/* MIME type";\n'
                "int n = 1'000'000;\n"
                "/* c */ #include <Metal/Metal.h>\n@import Metal;\n",
                encoding="utf-8",
            )
            (repo / "src" / "cli" / "bad.cpp").write_text(
                '#include "backend/common/backend.h"\n', encoding="utf-8"
            )
            (repo / "src" / "cli" / "bad_objc.mm").write_text(
                "int f(){return 0;}\n", encoding="utf-8"
            )
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("zero-GPU violation includes 'Metal/Metal.h'", res.stderr)
            self.assertIn("@import Metal", res.stderr)
            self.assertIn("cli cannot include backend", res.stderr)
            self.assertIn("Objective-C/C++ file in src/cli/", res.stderr)

    def test_agents_md_budget_claude_stub_and_markdown_links(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            # Code blocks and inline code should not trigger broken-link errors
            (repo / "docs" / "adr" / "0006.md").write_text(
                "# ADR 0006\n```cpp\ncallbacks[i](arg);\n```\nInline `[x](not/a/file.md)` ok.\n",
                encoding="utf-8",
            )
            self.assertEqual(run_checker(repo).returncode, 0)

            (repo / "docs" / "adr" / "0006.md").write_text(
                "# ADR\n[bad](missing.md) [escape](../../../../etc/hosts)\n",
                encoding="utf-8",
            )
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("broken link 'missing.md'", res.stderr)
            self.assertIn("link escapes repo root", res.stderr)

            (repo / "docs" / "adr" / "0006.md").write_text("# ADR\n", encoding="utf-8")
            (repo / "CLAUDE.md").write_text("missing import\n", encoding="utf-8")
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("CLAUDE.md", res.stderr)

            (repo / "CLAUDE.md").write_text("@AGENTS.md\n", encoding="utf-8")
            (repo / "AGENTS.md").write_text("x" * 16385, encoding="utf-8")
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("16384", res.stderr)

    def test_works_inside_skipped_ancestor_dir_and_self_test_from_other_cwd(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            wt = pathlib.Path(td) / ".worktrees" / "wt1"
            wt.mkdir(parents=True)
            repo = make_minimal_repo(wt)
            (repo / "src" / "base" / "big.cpp").write_text(
                "// line\n" * 801, encoding="utf-8"
            )
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("src/base/big.cpp", res.stderr)

            # Verify --self-test runs cleanly when cwd is outside repo_root
            (repo / "src" / "base" / "big.cpp").unlink()
            (repo / "tests" / "unit" / "tools").mkdir(parents=True)
            (
                repo / "tests" / "unit" / "tools" / "test_check_architecture.py"
            ).write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertTrue(True)\n",
                encoding="utf-8",
            )
            res_st = subprocess.run(
                [sys.executable, str(CHECKER), "--repo-root", str(repo), "--self-test"],
                cwd=pathlib.Path(td),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_st.returncode, 0, res_st.stderr + res_st.stdout)

    def test_scope_store_zero_gpu_and_subpackage_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "src" / "scope" / "store").mkdir(parents=True, exist_ok=True)
            (repo / "src" / "cli").mkdir(parents=True, exist_ok=True)
            (repo / "src" / "scope" / "store" / "scope_store.h").write_text(
                '#include "base/json.h"\n', encoding="utf-8"
            )
            (repo / "src" / "scope" / "scope_router.h").write_text(
                '#include "scope/store/scope_store.h"\n', encoding="utf-8"
            )
            (repo / "src" / "cli" / "ok_cli.cpp").write_text(
                '#include "scope/store/scope_store.h"\n', encoding="utf-8"
            )
            (repo / "src" / "runtime" / "ok_rt.cpp").write_text(
                '#include "scope/store/scope_store.h"\n', encoding="utf-8"
            )
            ok = run_checker(repo)
            self.assertEqual(ok.returncode, 0, ok.stderr)

            # cli and runtime may NOT include non-store src/scope/*
            (repo / "src" / "cli" / "bad_cli.cpp").write_text(
                '#include "scope/scope_router.h"\n', encoding="utf-8"
            )
            (repo / "src" / "runtime" / "bad_rt.cpp").write_text(
                '#include "scope/scope_router.h"\n', encoding="utf-8"
            )
            # scope/store may NOT include non-store scope, backend, or GPU headers
            (repo / "src" / "scope" / "store" / "bad_store.cpp").write_text(
                '#include "scope/scope_router.h"\n'
                '#include "backend/common/backend.h"\n'
                "#include <macrdna/metal.h>\n",
                encoding="utf-8",
            )
            # Top-level src/scope/ may NOT include private scope/store/internal/ headers
            (repo / "src" / "scope" / "bad_top_scope.cpp").write_text(
                '#include "scope/store/internal/secret.h"\n',
                encoding="utf-8",
            )
            bad = run_checker(repo)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(
                "bad_cli.cpp: layer violation (cli cannot include scope", bad.stderr
            )
            self.assertIn(
                "bad_rt.cpp: layer violation (runtime cannot include scope", bad.stderr
            )
            self.assertIn(
                "bad_store.cpp: layer violation (scope/store cannot include non-store scope",
                bad.stderr,
            )
            self.assertIn(
                "bad_store.cpp: layer violation (scope/store cannot include backend",
                bad.stderr,
            )
            self.assertIn(
                "bad_store.cpp: zero-GPU violation includes 'macrdna/metal.h'",
                bad.stderr,
            )
            self.assertIn(
                "bad_top_scope.cpp: includes private internal header 'scope/store/internal/secret.h'",
                bad.stderr,
            )

    def test_scope_internal_header_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            for d in (
                "src/scope/store/internal",
                "src/scope/router/internal",
                "src/scope/fit/internal",
                "src/scope/jobs/internal",
            ):
                (repo / d).mkdir(parents=True, exist_ok=True)
            (
                repo / "src" / "scope" / "store" / "internal" / "scope_store_internal.h"
            ).write_text("#pragma once\n", encoding="utf-8")
            (
                repo
                / "src"
                / "scope"
                / "router"
                / "internal"
                / "scope_router_internal.h"
            ).write_text("#pragma once\n", encoding="utf-8")
            # (d) Same-subpackage internal include is allowed
            (repo / "src" / "scope" / "router" / "scope_router.cpp").write_text(
                '#include "scope/router/internal/scope_router_internal.h"\n',
                encoding="utf-8",
            )
            ok = run_checker(repo)
            self.assertEqual(ok.returncode, 0, ok.stderr)

            # (a) Sibling subpackage -> scope/store/internal/ rejected
            (repo / "src" / "scope" / "router" / "scope_router.cpp").write_text(
                '#include "scope/router/internal/scope_router_internal.h"\n'
                '#include "scope/store/internal/scope_store_internal.h"\n',
                encoding="utf-8",
            )
            # (b) Public src/scope/*.h -> scope/router/internal/ rejected
            (repo / "src" / "scope" / "scope_router.h").write_text(
                '#include "scope/router/internal/scope_router_internal.h"\n',
                encoding="utf-8",
            )
            # (c) Sibling scope/fit/ -> scope/router/internal/ rejected
            (repo / "src" / "scope" / "fit" / "scope_fit_corpus.cpp").write_text(
                '#include "scope/router/internal/scope_router_internal.h"\n',
                encoding="utf-8",
            )
            bad = run_checker(repo)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(
                "src/scope/router/scope_router.cpp: includes private internal header 'scope/store/internal/scope_store_internal.h'",
                bad.stderr,
            )
            self.assertIn(
                "src/scope/scope_router.h: includes private internal header 'scope/router/internal/scope_router_internal.h'",
                bad.stderr,
            )
            self.assertIn(
                "src/scope/fit/scope_fit_corpus.cpp: includes private internal header 'scope/router/internal/scope_router_internal.h'",
                bad.stderr,
            )

    def test_legacy_engine_dir_and_include_loc_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = make_minimal_repo(pathlib.Path(td))
            (repo / "include" / "cinder").mkdir(parents=True)
            (repo / "include" / "cinder" / "version.h").write_text(
                "#define CINDER_API_VERSION_MAJOR 0\n", encoding="utf-8"
            )
            self.assertEqual(run_checker(repo).returncode, 0)

            (repo / "include" / "cinder" / "too_big.h").write_text(
                "// line\n" * 801, encoding="utf-8"
            )
            (repo / "engine").mkdir()
            res = run_checker(repo)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("legacy top-level engine/ directory", res.stderr)
            self.assertIn("include/cinder/too_big.h", res.stderr)


if __name__ == "__main__":
    unittest.main()
