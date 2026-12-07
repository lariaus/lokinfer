# What goes in git

lokinfer is a public repository. Only sources, docs, tests, scripts and the small recorded data they need
(`perf/*.json`, test vectors) are committed. Never commit, not even once in a commit that a later one deletes,
since the history is published with every push:

- **Build outputs**: CMake build trees (`build/`, `build-*/`), Cargo `target/` directories, `*.metallib`, `*.air`,
  object files, static and dynamic libraries, Xcode `DerivedData`, iOS `.app` / `.ipa` bundles.
- **Caches and run outputs**: `__pycache__/`, `.pytest_cache/`, `.venv/`, `/.cache/`, `/prof-runs/`, `/e2e-runs/`,
  model weights (`*.lkm`), traces (`*.trace`).
- **Machine-local files**: `lokinfer.local.json`, anything with home-directory paths, user names or e-mail
  addresses (build outputs usually contain absolute paths, which is one more reason to keep them out).

How this is enforced:

1. `.gitignore` covers every output directory the build and the tools create. A new tool that writes outputs inside
   the repository gets its `.gitignore` entry in the same commit as the tool.
2. `tests/python/test_repo_hygiene.py` fails if any tracked file matches a build or cache pattern (runs in the
   fast suite).
3. Before a commit, `git status --short` must list only files written by hand or by a recording script; anything
   else is either ignored or deleted, never added. Avoid `git add -A` in a tree that was just built.

If a build output does land in a commit that was not pushed yet, remove it from every unpushed commit
(`git filter-branch --index-filter 'git rm -r --cached --ignore-unmatch -q <dir>' -- <last tag>..<branch>`), not
with a follow-up delete commit. 2026-12-07: `tools/prof-lokinfer-rs/target/` (325 files, 126 MB, absolute paths)
had been committed on 2026-12-03 and was removed this way before the v0.0.3 tag.
