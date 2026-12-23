# Contributing

Thank you for considering a contribution.

1. Create a virtual environment with Python 3.10 or newer.
2. Install the package in editable mode: `pip install -e ".[dev]"`.
3. Run `ruff check .` and `pytest -q` before opening a pull request.
4. Keep public text in English, use SI units, and do not add unverified claims or numbers.
5. For new examples or result files, run the example script so that JSON, CSV and figures are generated from the code rather than edited by hand.
6. Add tests for new behaviour and compare numerical methods against analytic references where one exists.

Please open an issue before a large change so that the scope can be discussed.
