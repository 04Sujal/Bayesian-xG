# Bayesian-xG

A quantitative investigation of whether sequential Bayesian
estimation of individual football finishing ability improves
expected goals (xG) predictions.

## Overview

Traditional expected goals models estimate the probability of
scoring from a particular shot based on its characteristics.

This project investigates whether historical player-specific
finishing performance contains incremental predictive information
beyond conventional xG estimates.

The research compares static hierarchical Bayesian models,
online Bayesian updating, exponentially discounted likelihoods,
and dynamic latent state-space models.

## Dataset

Major League Soccer regular-season shot data from American Soccer Analysis, covering 2013 to 2025.

| Statistic | Value |
|---|---:|
| Seasons | 13 |
| Matches | 5,186 |
| Shots | 133,590 |
| Unique shooters | 2,362 |
| Final holdout shots | 25,749 |
| Final holdout goals | 2,745 |

The primary modelling sample excludes penalties and own goals.

## Methodology

### Baseline models

- Original ASA expected goals.
- Logistic recalibration of ASA xG.
- Independently trained spline-based logistic regression.
- Independently trained gradient-boosted xG.

### Bayesian player adjustments

Player finishing effects are introduced on the log-odds scale:

```math
\log\left(\frac{p_{ij,t}}{1-p_{ij,t}}\right) = \log\left(\frac{q_{ij,t}}{1-q_{ij,t}}\right) + \alpha_{j,t}
```

where:

- $p_{ij,t}$ is the adjusted scoring probability.
- $q_{ij,t}$ is the underlying xG probability.
- $\alpha_{j,t}$ is the player-specific finishing effect.

The static player effect is regularized through a Gaussian population prior.

### Evaluation framework

Chronological periods are separated into:

| Period | Purpose |
|---|---|
| 2013–2020 | Development and exploratory analysis |
| 2021–2023 | Validation and model selection |
| 2024–2025 | Final holdout evaluation |

Baseline models are estimated through expanding historical
windows. Player-level posterior distributions are updated
after each UTC calendar day's observations.

Final model specifications are selected using the validation
period and frozen before evaluating the final holdout.

Evaluation metrics include:

- Log loss
- Brier score
- Player-season MAE
- Player-season RMSE
- Probability calibration
- Paired calendar-month and player-cluster bootstrap intervals

## Key findings

Strongly regularized player-specific Bayesian adjustments
provide small but consistent incremental improvements over
their underlying xG baselines.

Persistent finishing effects outperform the tested temporary
form and mixed state-space specifications during validation.

However, global recalibration deteriorates during the final
holdout, and the complete Bayesian-adjusted ASA model does
not outperform original ASA xG on shot-level log loss.

### Final holdout results: 2024–2025

| Model | Log Loss | Brier Score | Goal RMSE |
|---|---:|---:|---:|
| Original ASA xG | **0.278670** | **0.080050** | 1.337934 |
| Recalibrated ASA xG | 0.279512 | 0.080399 | 1.360886 |
| Bayesian ASA xG | 0.279373 | 0.080381 | **1.332525** |
| Independent boosted xG | 0.289585 | 0.083033 | 1.363356 |
| Bayesian independent xG | 0.289475 | 0.083014 | 1.333861 |

Bayesian player adjustments reduce final holdout log loss by
approximately:

- 0.050% relative to recalibrated ASA xG.
- 0.038% relative to independently constructed xG.

The ASA improvement has positive nominal 95% confidence
intervals under both calendar-month and player-cluster
bootstrap procedures.

The independent model's player-cluster interval includes zero.

The original ASA model remains the strongest standalone
shot-level forecasting model in the holdout.

## Interactive dashboard

### Research Overview

![Research Overview](assets/dashboard_overview.png)

### Player Explorer

![Player Explorer](assets/player_explorer.png)

### Calibration Analysis

![Calibration Analysis](assets/calibration_analysis.png)

A Streamlit dashboard provides:

- Holdout model performance comparisons.
- Bootstrap uncertainty visualization.
- Individual player finishing ability estimates.
- Approximate posterior credible intervals.
- Cumulative actual and expected goals.
- Probability calibration analysis.

After generating the required research outputs, launch it with:

```bash
streamlit run dashboard.py
```

## Repository structure

```text
Bayesian-xG/
├── src/
│   ├── Data acquisition and validation scripts
│   ├── Exploratory finishing persistence analysis
│   ├── Static and dynamic Bayesian experiments
│   ├── Independent xG modelling
│   ├── Bootstrap uncertainty analysis
│   ├── Validation and final holdout evaluation
├── tests/
│   └── test_results.py
├── results/
│   └── Selected aggregate research outputs
├── dashboard.py
├── requirements.txt
├── requirements-lock.txt
├── RESEARCH_LOG.md
└── README.md
```

## Reproducibility

### Environment setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Exact package versions are recorded in `requirements-lock.txt`.

### Data acquisition and validation

```bash
python src/audit_asa_coverage.py
python src/download_asa_shots.py
python src/validate_asa.py
python src/audit_score_mismatches.py
python src/reconcile_asa.py
```

### Model development

```bash
python src/explore_finishing.py
python src/pilot_static_bayes.py
python src/pilot_dynamic_bayes.py
python src/pilot_own_xg.py
python src/pilot_state_space.py
python src/evaluate_uncertainty.py
```

### Validation and final evaluation

```bash
python src/validate_models.py
python src/final_holdout.py
```

### Launch the dashboard

```bash
streamlit run dashboard.py
```

Raw datasets and large intermediate prediction files are excluded
from version control and generated locally by the research pipeline.

Historical API revisions may affect exact dataset replication.
The regression tests correspond to the original research snapshot.

## Testing

After generating the dataset and final results, execute:

```bash
python -m unittest discover -s tests -v
```

The repository includes 18 regression and integrity tests
covering dataset consistency, holdout coverage, prediction
validity, posterior outputs, frozen model selection and
reproduction of saved evaluation metrics.

## Limitations

- The analysis is restricted to MLS.
- Player-specific effects may partly reflect omitted shot
  characteristics rather than intrinsic finishing ability.
- ASA's original historical xG model training cutoff has not
  been independently verified.
- Bayesian posterior distributions use approximate Gaussian
  moment matching.
- Bootstrap confidence intervals are conditional on fitted
  predictions and do not jointly capture every source of
  dependence.
- Goal-count predictions are conditional on realized shot
  opportunities and sequentially available player history.
  They are not pre-match or preseason forecasts.
- The observed predictive improvements are small and do not
  establish commercial trading or betting profitability.

## Future extensions

- Hierarchical modelling of shot execution using post-shot xG.
- Cross-league validation.
- Detection of temporal calibration deterioration.
- Field tilt and territorial dominance analysis.
- Joint modelling of chance generation and finishing ability.
- Pre-match probabilistic goal forecasts.

## Data attribution

Shot data is sourced from
[American Soccer Analysis](https://www.americansocceranalysis.com/).

The ASA API's data is identified by its official client
documentation as licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Original datasets are not redistributed in this repository.

## References

Scholtes, A., and Karakuş, O. (2024).
Bayes-xG: player and position correction on expected goals (xG)
using Bayesian hierarchical approach.
*Frontiers in Sports and Active Living*.

https://doi.org/10.3389/fspor.2024.1348983

Davis, J., and Robberechts, P. (2024).
Biases in Expected Goals Models Confound Finishing Ability.

https://arxiv.org/abs/2401.09940

## Author

Sujal Kumar

Master of Financial Mathematics  
North Carolina State University

Independent quantitative research project.