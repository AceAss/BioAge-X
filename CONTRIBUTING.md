# Contributing

Contributions are welcome: fixes, tests, documentation, new data sources, new models. This page says how to work on the project and
which rules protect the integrity of its results.

## Set up

```bash
git clone https://github.com/AceAss/BioAge-X && cd BioAge-X
python -m venv .venv && source .venv/bin/activate
pip install -e ".[web,dev]"
python -m pytest tests -q          # offline; tests for optional extras skip when the extra is missing
```

The optional extras are `boost` (XGBoost), `explain` (SHAP), `integrations` and `gnn` (layers inherited from version 1.0).
CI runs the suite on Python 3.10 to 3.13 on Linux and on Python 3.12 on Windows and macOS, runs `ruff check .`, and checks that
the built wheel contains the web interface.

The browser smoke test is separate because it needs Chromium:

```bash
pip install playwright && playwright install chromium
python scripts/ui_smoke.py
```

## Rules that protect the results

These are not style preferences. A change that breaks one will be asked to change.

1. **Nothing is fitted outside a training fold.** Every statistic that depends on the data (imputation values, scaling, feature
   screening, tuning) is learned inside the fold. A new preprocessing step needs a test with a positive control: show that the
   leaky version looks better on shuffled ages and the in-fold version does not (see `test_protocol.py`).
2. **No invented clock coefficients.** Horvath and Hannum weights come only from the official tables a user supplies in
   `data/reference/`. Do not type, approximate or retrain them into the code.
3. **Data kind is always visible.** Real, simulated and uploaded data carry a provenance record, and every report, model and result
   says which it is. Simulated data must be impossible to mistake for real data.
4. **Methods are labelled.** An attribution says whether it is exact, TreeSHAP or sampled. An optional package that is missing is
   reported as missing; its feature is never replaced silently by another.
5. **No clinical claims.** Do not add wording or features that present an estimate as a diagnosis, prognosis or advice.
6. **Say what was not checked.** If a change cannot be verified in your environment (a live download, an optional package), say so
   in the pull request and in [docs/VALIDATION.md](docs/VALIDATION.md).

## Code

* Python 3.10 or newer, type hints on public functions, line length 140 (a convention). Run `ruff check .` before you push: CI runs it
  with ruff's default rules (unused imports and variables, undefined names, bare `except`, and similar), written out in
  `pyproject.toml`. Write files with an explicit encoding and line ending when a test depends on them; the suite runs on Windows.
* Tests must run offline. Network code is tested against a local server, never the real one.
* Keep the interface free of a build step: static ES modules under `bioage/web/static/js/`. Build elements with `h()` from `dom.js`,
  which inserts strings as text; never assign HTML. `tests/test_api.py` checks that every import and API path the interface uses
  exists, so a typo fails a test instead of a page.
* New charts follow [docs/DESIGN.md](docs/DESIGN.md): colour only for meaning, a table behind every figure, drawn at the column width.
* Change the protocol only together with [docs/METHODS.md](docs/METHODS.md) and a note in [CHANGELOG.md](CHANGELOG.md).

## Pull requests

Describe what changed and why, how you checked it, and what you could not check. Keep unrelated changes out. If the change affects
numbers in a report, say how and why.

By contributing you agree that your contribution is licensed under the Apache License 2.0. Please follow the
[Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, see [SECURITY.md](SECURITY.md) and do not open a public issue.
