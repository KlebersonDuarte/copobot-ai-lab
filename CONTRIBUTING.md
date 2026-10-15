# Contributing and learning

## Branch workflow

- `main`: validated, usable version.
- `develop`: integration branch for upcoming stages.
- `feat/<name>`: one feature per branch.
- `fix/<name>`: isolated bug fixes.
- `docs/<name>`: documentation-only changes.

Recommended workflow: update `develop` → create a branch → implement → test → review the diff → merge into `develop` → validate → merge into `main`.

## Conventional Commits

Format: `type(optional-scope): short description`

- `feat:` new feature
- `fix:` bug fix
- `test:` tests
- `docs:` documentation
- `refactor:` code restructuring without behavior changes
- `build:` dependencies or packaging
- `ci:` continuous integration automation
- `chore:` maintenance

Examples: `feat(neuron): implement sigmoid activation`, `test(neuron): cover invalid inputs`. Prefer small commits that explain one decision.

## Pre-merge checklist

1. Tests pass (`python -m unittest discover -s tests -v` or `pytest`).
2. The example runs successfully.
3. Documentation explains why the change exists and how to verify it.
4. The diff contains no secrets, tokens, personal data, or generated files.
5. The commit message follows Conventional Commits.

## Learning principle

Try implementing the solution before looking at the complete reference. Write down your hypothesis, run the test, observe the result, and only then compare it with the code.
