# Changelog

## 1.0.0 (2026-12-12)

First public flagship release: 52 executed Jupyter notebooks (26 chapters + 26
worked-solution notebooks), SVD-stabilised and affine-invariant `errprop` 1.0.0,
3-tier stratified external validation (`110 / 110` checks), publication
`josey2024` figure styling, and a 23-job cross-platform CI pipeline.

### Core `errprop` 1.0.0 scientific and numerical upgrades

- **Mean-centred Saltelli/Jansen Sobol indices (`errprop.sensitivity`)**:
  `sobol_indices` now centres $\mathbf{f}(\mathsf{B})$ by the pooled sample mean
  before forming the first-order cross-product, restoring exact shift and scale
  invariance ($Y \mapsto c_0 + c_1 Y$) when $|\mathbb{E}[Y]| \gg \sigma_Y$.
- **Thin-SVD weighted least squares (`errprop.fitting`, `errprop.extra`)**:
  `general_linear_fit` and `nonlinear_fit` solve directly on the whitened design
  matrix / Jacobian via thin singular-value decomposition rather than forming
  normal equations $\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A}$, avoiding
  $\kappa(\mathsf{A})^2$ condition-number squaring and detecting numerical rank
  deficiency cleanly. `nonlinear_fit` switches automatically to Trust-Region
  Reflective (`method="trf"`) when parameter `bounds` are supplied.
- **Scale-aware finite differences and metrological guards**:
  `propagate` passes $\sqrt{\operatorname{diag}(\mathsf{C}_x)}$ to `jacobian` so
  zero-valued inputs with large-unit covariance matrices receive properly scaled
  steps; `observed_order` enforces Roache monotone-difference sign consistency;
  `weighted_mean`, `monte_carlo`, `block_sem`, `poisson_interval`, `mad`,
  `huber_location`, `round_to_uncertainty`, `format_result`, and
  `format_concise` validate all domain preconditions and eliminate IEEE-754
  `-0.0` formatting artefacts.
- **Minimal core wheel, bundled MD dataset, and lazy `plotting` submodule**:
  `errprop` core requires only `numpy` and `scipy`; `errprop.plotting` (with the
  14-stop `josey2024` diverging palette, `figure(ncols <= 2)`, `panel_label`,
  and `slope_triangle`) is lazy-loaded via `__getattr__`; `ep.load_lj_md()`
  loads the bundled Lennard-Jones NVE molecular-dynamics benchmark seamlessly in
  standalone Google Colab and installed wheels.

### Pedagogy, worked solutions, and verification

- **26 executed worked-solution notebooks (`solutions/01_solutions.ipynb`–`26_solutions.ipynb`)**
  answering every exercise in the book with derivations, executable NumPy/SciPy
  implementations, quantitative `assert` checks, and `josey2024` figures.
- **Reproducible percent-format pipeline**: all 52 notebooks are generated from
  `lessons/*.py` and `solution_lessons/*.py` via `tools/build_notebooks.py`,
  executed deterministically in single-threaded BLAS kernels, and verified by
  `tools/check_notebooks.py`.
- **6-part *Learning by Computing* chapter structure**: standalone Google Colab
  `find_spec` bootstrap, `Learning Objectives`, `Physical Principles` with
  Notation & Units tables, `Inside the Algorithm` + `Numerical Watch-Outs`,
  self-verifying `assert` checks, `How to Read the Figures`, and
  `Summary and Self-Check Questions`.
- **3-tier stratified validation (`docs/validate.py` → `docs/VALIDATION.md`)**:
  110 checks spanning analytical invariants, JCGM 100:2008 Annex H.2/H.3,
  NIST StRD (`Norris`, `Misra1a`), SciPy cross-checks, and Monte Carlo coverage,
  alongside `docs/notation.md` and `docs/THEORY.md`.

## 0.3.0 (2026-11-12)

The repository is reorganised as a book in five parts with 26 chapters, and
grows from 13 to 26 notebooks.

### New chapters

- **2. Measuring instruments**: static characteristics; resolution and
  dithering; calibration and accuracy specifications; first-order dynamic
  response and lag correction.
- **Part II, Probability and statistics** (Chapters 5–10): distributions and
  the central limit theorem; counting statistics; estimators and maximum
  likelihood; hypothesis tests; outliers and robust estimation; Monte Carlo
  methods.
- **14. Nonlinear least squares** and **15. Fitting counts: maximum
  likelihood**.
- **19. Numerical error**.
- Worked examples **24. Half-life from decay counts**, **25. Calibration curve
  and detection limit** and **26. Tolerance stack-up and inspection**.

## 0.2.0

- Added "Rules of thumb, tested" (Notebook 5) and "Sensitivity analysis and
  uncertainty budgets" (A4); `errprop.sensitivity`.

## 0.1.0

- First release: core notebooks 1–4, advanced A1–A3, examples E1–E4 and the
  `errprop` module.
