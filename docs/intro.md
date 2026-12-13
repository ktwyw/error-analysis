# Error analysis and propagation across disciplines

*Evaluating, propagating and reporting measurement uncertainty — from the first
$\pm$ to the covariance matrix of a nonlinear fit, with 26 executed chapters
and 26 worked-solution notebooks.*

Every number in science and engineering comes with an uncertainty, yet the
subject is often taught once, as a list of first-year laboratory recipes, and
seldom carried into the settings where it matters most: weighted and nonlinear
curve fitting, low-count histograms, serially correlated simulation trajectories,
floating-point conditioning, global sensitivity budgets, and systematic model
errors that no formula for random scatter will reveal. This open textbook
treats error analysis as one connected subject governed by a single linear
algebraic and probabilistic backbone.

Each of the **26 chapters** is an executed, self-verifying Jupyter notebook
paired with a complete **worked-solution notebook** (`solutions/`). Every
estimator or propagation rule is derived from physical and statistical
principles, implemented transparently from scratch in NumPy/SciPy before
calling the companion `errprop` module, and tested over thousands of synthetic
or molecular-dynamics experiments whose true generating parameters are known.

* **Core** chapters require only partial derivatives and introductory Python.
* **Advanced** chapters address graduate students and researchers who fit
  models, run simulations, or prepare metrological uncertainty budgets.
* **Reference pages:** [Reading guide](reading_guide.md) ·
  [Notation](notation.md) · [Mathematical theory](THEORY.md) ·
  [Stratified validation report](VALIDATION.md) · [References](references.md).

### Part I. Measurement and uncertainty

| Chapter | Track | Topics | Solutions |
|---|:-:|---|:-:|
| [1. Measurements, errors and how to report a result](../notebooks/part1_measurement/01_measurement_and_uncertainty.ipynb) | core | error vs uncertainty; random and systematic effects; Type A and Type B evaluation; quadrature; rounding and reporting; comparing results | [Solutions 01](../solutions/01_solutions.ipynb) |
| [2. Measuring instruments](../notebooks/part1_measurement/02_measuring_instruments.ipynb) | core | static characteristics; resolution, noise and dithering; calibration and accuracy specifications; first-order dynamic response and lag correction | [Solutions 02](../solutions/02_solutions.ipynb) |
| [3. Propagation of uncertainty](../notebooks/part1_measurement/03_propagation_of_uncertainty.ipynb) | core | the propagation law; rules for sums, products and powers; uncertainty budgets; Monte Carlo check; differences of nearly equal numbers | [Solutions 03](../solutions/03_solutions.ipynb) |
| [4. Repeated measurements](../notebooks/part1_measurement/04_repeated_measurements.ipynb) | core | standard deviation and standard error; the uncertainty of the uncertainty; Student's $t$; what averaging does not cure; weighted mean | [Solutions 04](../solutions/04_solutions.ipynb) |

### Part II. Probability and statistics

| Chapter | Track | Topics | Solutions |
|---|:-:|---|:-:|
| [5. Probability distributions and the central limit theorem](../notebooks/part2_probability_statistics/05_probability_distributions.ipynb) | core | binomial, Poisson, normal, uniform, exponential and Cauchy distributions; the central limit theorem; $\chi^2$, $t$ and $F$ | [Solutions 05](../solutions/05_solutions.ipynb) |
| [6. Counting statistics](../notebooks/part2_probability_statistics/06_counting_statistics.ipynb) | core | the square-root rule and the dispersion test; background subtraction and counting-time split; Garwood intervals for small counts; dead time | [Solutions 06](../solutions/06_solutions.ipynb) |
| [7. Estimators and maximum likelihood](../notebooks/part2_probability_statistics/07_estimators_and_maximum_likelihood.ipynb) | advanced | bias, variance and mean-square error; efficient and inefficient estimators; maximum likelihood; likelihood intervals; Cramér–Rao bound | [Solutions 07](../solutions/07_solutions.ipynb) |
| [8. Hypothesis tests and goodness of fit](../notebooks/part2_probability_statistics/08_hypothesis_tests.ipynb) | core | p-values, power and errors of both kinds; $z$, $t$ and Welch tests; $\chi^2$ and Shapiro–Wilk tests; $F$ test; correlation; multiple testing | [Solutions 08](../solutions/08_solutions.ipynb) |
| [9. Outliers and the rejection of data](../notebooks/part2_probability_statistics/09_outliers_and_data_rejection.ipynb) | core | Chauvenet's criterion tested; robust estimators (median, MAD, trimmed mean, Huber); the bootstrap; a policy for suspect data | [Solutions 09](../solutions/09_solutions.ipynb) |
| [10. Monte Carlo methods](../notebooks/part2_probability_statistics/10_monte_carlo_methods.ipynb) | advanced | sampling by inverse transform and rejection; correlated inputs; accuracy of a Monte Carlo estimate; Latin hypercube sampling | [Solutions 10](../solutions/10_solutions.ipynb) |

### Part III. Data analysis

| Chapter | Track | Topics | Solutions |
|---|:-:|---|:-:|
| [11. Fitting a straight line](../notebooks/part3_data_analysis/11_fitting_a_straight_line.ipynb) | core | least squares and parameter uncertainties; residuals; weighted fits and $\chi^2$; coverage check; pitfalls | [Solutions 11](../solutions/11_solutions.ipynb) |
| [12. Covariance and the limits of linearisation](../notebooks/part3_data_analysis/12_covariance_and_limits_of_linearisation.ipynb) | advanced | the general law $\mathsf{C}_y = \mathsf{J}\,\mathsf{C}_x\,\mathsf{J}^{\mathsf{T}}$; shared errors; staged calculations; second-order bias; Monte Carlo propagation | [Solutions 12](../solutions/12_solutions.ipynb) |
| [13. Fit parameters and their covariance](../notebooks/part3_data_analysis/13_fit_parameter_covariance.ipynb) | advanced | SVD matrix form of least squares; correlated slope and intercept; centring; transformed data and weights; errors in both variables (Deming/York) | [Solutions 13](../solutions/13_solutions.ipynb) |
| [14. Nonlinear least squares](../notebooks/part3_data_analysis/14_nonlinear_least_squares.ipynb) | advanced | Gauss–Newton and Levenberg–Marquardt; local minima and starting values; covariance at the minimum; profile $\Delta\chi^2$ intervals; derived quantities | [Solutions 14](../solutions/14_solutions.ipynb) |
| [15. Fitting counts: maximum likelihood](../notebooks/part3_data_analysis/15_maximum_likelihood_fitting.ipynb) | advanced | Neyman vs Pearson $\chi^2$ vs Baker–Cousins Poisson likelihood for histograms; goodness of fit with few counts; unbinned likelihood | [Solutions 15](../solutions/15_solutions.ipynb) |
| [16. Rules of thumb, tested](../notebooks/part3_data_analysis/16_rules_of_thumb_tested.ipynb) | core | nine rules from laboratory guides tested by simulation: worst case vs quadrature, overlapping error bars, linearisation limits, dependency trap, significant figures | [Solutions 16](../solutions/16_solutions.ipynb) |

### Part IV. Advanced topics

| Chapter | Track | Topics | Solutions |
|---|:-:|---|:-:|
| [17. Correlated data and block averaging](../notebooks/part4_advanced/17_correlated_data_and_block_averaging.ipynb) | advanced | variance of the mean of a time series; Sokal integrated autocorrelation time; Flyvbjerg–Petersen blocking; coverage test; block jackknife | [Solutions 17](../solutions/17_solutions.ipynb) |
| [18. Sensitivity analysis and uncertainty budgets](../notebooks/part4_advanced/18_sensitivity_analysis_and_budgets.ipynb) | advanced | sensitivity, elasticity and importance; bottom-up vs top-down and the Birge ratio; centred Sobol indices; aleatory vs epistemic uncertainty; model-form error | [Solutions 18](../solutions/18_solutions.ipynb) |
| [19. Numerical error](../notebooks/part4_advanced/19_numerical_error.ipynb) | advanced | floating point and cancellation; Welford's algorithm; conditioning; step size of numerical derivatives; Richardson extrapolation; symplectic integration | [Solutions 19](../solutions/19_solutions.ipynb) |

### Part V. Worked examples

| Chapter | Track | Topics | Solutions |
|---|:-:|---|:-:|
| [20. Physics: the acceleration of gravity from a pendulum](../notebooks/part5_examples/20_pendulum_g.ipynb) | core | physics: a systematic error that shows up as a trend; a fit that absorbs it; a correction common to all points | [Solutions 20](../solutions/20_solutions.ipynb) |
| [21. Chemical engineering: viscosity from a falling sphere](../notebooks/part5_examples/21_falling_sphere_viscosity.ipynb) | core | chemical engineering: Type B evaluation; a full budget; Faxén wall correction fourteen times the random budget; explicit model uncertainty | [Solutions 21](../solutions/21_solutions.ipynb) |
| [22. Chemistry: activation energy from an Arrhenius plot](../notebooks/part5_examples/22_arrhenius_activation_energy.ipynb) | advanced | chemistry: parameters with correlation $0.999$; prediction with and without covariance; the statistical compensation effect | [Solutions 22](../solutions/22_solutions.ipynb) |
| [23. Molecular simulation: pressure and diffusion in a Lennard-Jones liquid](../notebooks/part5_examples/23_md_lennard_jones.ipynb) | advanced | molecular simulation: correlated NVE time series; block averaging on MD data; Einstein diffusion and Yeh–Hummer finite-size correction | [Solutions 23](../solutions/23_solutions.ipynb) |
| [24. Nuclear physics: a half-life from decay counts](../notebooks/part5_examples/24_radioactive_decay_counts.ipynb) | advanced | nuclear physics: why the log-linear fit is biased; signal plus background in the Poisson likelihood; checking four methods by simulation | [Solutions 24](../solutions/24_solutions.ipynb) |
| [25. Analytical chemistry: a calibration curve and its detection limit](../notebooks/part5_examples/25_calibration_curve_detection_limit.ipynb) | core | analytical chemistry: inverse prediction and its uncertainty; Currie decision threshold $x_C$ and detection limit $x_D$; the $3s$ rule tested | [Solutions 25](../solutions/25_solutions.ipynb) |
| [26. Mechanical engineering: tolerance stack-up and inspection](../notebooks/part5_examples/26_tolerance_stack_up.ipynb) | core | mechanical engineering: worst case vs RSS vs Monte Carlo tolerancing; yield and $C_{pk}$; the Abbe error; ISO 14253-1 guard bands | [Solutions 26](../solutions/26_solutions.ipynb) |

## Author, Licence and Citation

**Yanwei Wang** · School of Engineering, Nazarbayev University, Astana, Kazakhstan ·
[NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) ·
ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) ·
[wangyanwei@gmail.com](mailto:wangyanwei@gmail.com)

Code: MIT. Text, figures and datasets: CC BY 4.0 (third-party benchmark values
remain under their original sources). Please cite via `CITATION.cff` in the
[GitHub repository](https://github.com/ktwyw/error-analysis).
