# Contributing

Corrections to derivations, numerical edge cases, citations, figure layouts,
or worked solutions are welcome as
[GitHub issues](https://github.com/ktwyw/error-analysis/issues) or pull
requests.

## Development workflow

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
python docs/validate.py --no-write --strict
python tools/build_notebooks.py --check
python tools/check_notebooks.py
```

### Editing notebooks

All 26 chapter notebooks (`notebooks/part*/*.ipynb`) and 26 worked-solution
notebooks (`solutions/*_solutions.ipynb`) are generated deterministically from
percent-format Python sources in `lessons/` and `solution_lessons/`:

1. Edit the corresponding `.py` file in `lessons/` or `solution_lessons/`.
2. Rebuild the `.ipynb` file(s): `python tools/build_notebooks.py --only 03`
3. Execute in a fresh single-threaded BLAS kernel and verify hygiene:
   `python tools/check_notebooks.py --execute --pattern "03_*.ipynb"`

## Licensing

By submitting a pull request, you agree that code contributions are licensed
under the [MIT Licence](LICENSE) and prose, figure, and dataset contributions
under [CC BY 4.0](DATA_LICENSE.md).
