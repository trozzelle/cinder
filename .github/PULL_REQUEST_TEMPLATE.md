## Summary

<!-- Briefly describe what this PR changes and why. -->

## Verification

Explicitly mark each affected backend/platform as **`verified`** (with commands/models run) or **`unrun`**:

- **CPU:** `verified` / `unrun` (commands: ...)
- **Metal 4:** `verified` / `unrun` (commands: ...)
- **R9700 HIP:** `verified` / `unrun` (commands: ...)

## Checklist

- [ ] Commit messages and PR title follow Conventional Commits (`<type>(<scope>): <summary>`).
- [ ] `make check-architecture check-format-seams check-runtime-seams check-serving-seams` passes.
- [ ] Relevant offline unit tests and `make test-asan-cpu` (or `make test-asan`) pass cleanly with `-Wall -Wextra -Werror`.
- [ ] `make test-cinder-install` passes (when touching CLI, packaging, install scripts, or staged artifacts).
- [ ] Documentation updated where behavior, flags, or contracts changed.
