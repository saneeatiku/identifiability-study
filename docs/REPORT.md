# Report

## 1. Question and contribution
When do PINN, variational and MCMC intervals for ODE parameters achieve nominal coverage,
and when is a parameter not identified? The ingredients are established: profile likelihood
(Raue et al. 2009), simulation-based calibration (Talts et al. 2018), its blindness to
posteriors that ignore data unless test quantities depend on the data (Modrak et al. 2023),
PINNs (Raissi et al. 2019) and Bayesian PINNs (Yang et al. 2021). The contribution is modest:
a like-for-like comparison across a noise x window x structure grid, with a held-out test of a
diagnostic rule. The literature search was brief, not systematic; novelty is not guaranteed.

## 2. Design
See PROTOCOL.md. Priors are N(0,1) on transformed parameters; observation noise is
log-normal with known sd; 24 observations per data set; 100 data sets per cell (PINN 40);
9 cells per scenario. "Identified / weak / not identified" = median NUTS contraction
>= 0.9 / 0.5-0.9 / < 0.5. This class is prior-dependent and is not structural identifiability.

## 3. Structural check (ratio of smallest to largest sensitivity singular value)
| scenario | params | median_ratio | max_ratio |
|---|---|---|---|
| sir2 | 2 | 4.0e-01 | 4.5e-01 |
| sir_rep | 4 | 4.8e-02 | 1.1e-01 |
| sir_sus | 5 | 6.9e-17 | 2.0e-16 |
| lv_full | 4 | 4.3e-02 | 4.9e-02 |
| lv_prey | 5 | 7.6e-17 | 1.5e-16 |
| seir | 5 | 3.7e-03 | 6.8e-03 |

## 4. Coverage, development systems (mean over cell-parameter combinations)
| Method | identified (95 % / 50 %) | weak (95 % / 50 %) | not identified (95 % / 50 %) | Worst cell (95 %) |
|---|---|---|---|---|
| NUTS | 0.94 / 0.51 | 0.94 / 0.50 | 0.94 / 0.50 | 0.86 |
| Profile likelihood | 0.95 / 0.55 | 0.98 / 0.72 | 0.99 / 0.87 | 0.87 |
| MAP-Laplace | 0.95 / 0.51 | 0.94 / 0.50 | 0.94 / 0.49 | 0.87 |
| VI full-rank | 0.88 / 0.45 | 0.82 / 0.39 | 0.78 / 0.36 | 0.24 |
| VI mean-field | 0.32 / 0.12 | 0.26 / 0.09 | 0.26 / 0.09 | 0.00 |
| PINN-Laplace | 0.90 / 0.52 | 0.90 / 0.47 | 0.93 / 0.48 | 0.25 |

## 5. Coverage, held-out SEIR
| Method | identified (95 % / 50 %) | weak (95 % / 50 %) | not identified (95 % / 50 %) | Worst cell (95 %) |
|---|---|---|---|---|
| NUTS | 0.91 / 0.48 | 0.94 / 0.49 | 0.94 / 0.52 | 0.87 |
| Profile likelihood | 0.96 / 0.53 | 0.98 / 0.66 | 0.99 / 0.73 | 0.92 |
| MAP-Laplace | 0.92 / 0.47 | 0.95 / 0.49 | 0.95 / 0.51 | 0.88 |
| VI full-rank | 0.69 / 0.27 | 0.76 / 0.33 | 0.84 / 0.41 | 0.51 |
| VI mean-field | 0.14 / 0.06 | 0.21 / 0.08 | 0.26 / 0.09 | 0.00 |
| PINN-Laplace | 0.66 / 0.28 | 0.78 / 0.39 | 0.71 / 0.34 | 0.12 |

The SEIR "identified" group has only 6 cell-parameter combinations.

## 6. Coverage at a fixed adverse truth (sd 0.1, long window, 100 noise replicates)
Truths were chosen to be hard (2 prior sd from the centre, pulling against the
unidentifiable direction). They show what averaging can hide, not typical performance.
The fully observed Lotka-Volterra control stayed at 0.94-0.98 for all methods tested.
For the unidentifiable parameters NUTS covered 0.01-0.30, Laplace 0.00-0.17 and profile
likelihood 1.00 (open intervals). Numbers: results/extras.csv.

## 7. Ablations
* PINN ensemble of 5 initialisations (SIR): 95 % coverage 0.00. Members reach the same optimum,
  so their spread carries no information about observation noise.
* PINN physics sd: at sd 0.01, coverage on the long-window prey-only system fell to 0.35-0.70
  (20 data sets); at 1.0 it was 0.75-0.90; the default 0.1 gave 0.20-0.85. No setting was
  reliably good there. Elsewhere the effect was small.
* Prior width x2: posterior sd of the unidentifiable pair (beta, y0) doubled; other
  Lotka-Volterra prey-only parameters rose by about a quarter; fully observed unchanged.
  SIR with unknown susceptible fraction showed the same pattern (s0 0.58 to 1.03).
* VI optimiser: rescaling by the Laplace sd on four SIR cells left spreads and coverage
  essentially unchanged, so under-coverage there is not a step-size artefact.

## 8. The rule of thumb (frozen before SEIR was run)
Flag a parameter if its Laplace sd exceeds 0.52 prior sd. "Failure" = 95 % width off by more
than 25 % from NUTS, or centre off by more than 0.25 NUTS sd.

Development:

| cheap method | failure rate | auc | sensitivity | specificity |
|---|---|---|---|---|
| lap | 0.06 | 0.61 | 0.67 | 0.52 |
| vif | 0.37 | 0.66 | 0.64 | 0.59 |
| vim | 0.98 | 0.94 | 0.51 | 1.0 |
| pinn | 0.25 | 0.33 | 0.32 | 0.44 |
| lap_converged_only | 0.04 | 0.65 | 0.7 | 0.53 |

SEIR:

| cheap method | failure rate | auc | sensitivity | specificity |
|---|---|---|---|---|
| lap | 0.12 | 0.21 | 0.24 | 0.37 |
| vif | 0.57 | 0.35 | 0.49 | 0.29 |
| vim | 1.0 | n/a | 0.58 | n/a |
| pinn | 0.56 | 0.46 | 0.57 | 0.36 |

It does not work. AUC below 0.5 means the ordering reversed. We did not re-tune it.
Mean-field VI failed on every SEIR case, so AUC is undefined there.

## 9. Verdicts on the hypotheses
* H1 (identified: all within 0.95 +/- 0.05): holds on average for NUTS, Laplace and profile
  likelihood on development data; fails for VI; some individual cells fall to 0.87.
* H2 (mean-field under-covers with correlation): consistent. Correlation was not isolated
  as a factor, so this is support rather than a test.
* H3 (Gaussian approximations degrade when weakly identified): mixed. True for VI;
  MAP-Laplace average coverage stayed near nominal.
* H4 (averaged SBC passes while fixed-truth coverage fails): supported.
* H5 (Laplace sd predicts failure): rejected.

The suggested workflow in the README was written after seeing all results, including SEIR,
so it is a hypothesis for future work, not a validated rule.

## 10. Limitations
* NUTS did not converge everywhere. R-hat > 1.01 affected 36 % of data sets in the SIR
  unknown-susceptible scenario (4.6 % above 1.05), 23 % for SEIR and 18 % for SIR with
  reporting fraction. Longer reruns were applied to clear failures (R-hat > 1.05 or
  ESS < 100) only partly there and not at all for SEIR. Restricting to R-hat <= 1.01 changed
  NUTS average coverage by at most 0.01 (column cov95_conv), but selection could bias this.
* PINN hit its iteration cap in 33 % (both species) and 27 % (prey only) of Lotka-Volterra
  fits; coverage was 0.76 for capped against 0.89 for finished fits. One small architecture.
* Known noise level, correctly specified model, synthetic data, three ODE families.
* Profile-likelihood coverage uses the chi-square reference, not valid under non-identifiability.
* No multiple-testing correction for the per-cell uniformity flags.

## 11. Deviations from the protocol
* NUTS: NumPyro's mass-matrix regularisation was switched off (it degraded sampling of very
  narrow posteriors), draws raised from 500 to 750, and all development NUTS runs repeated.
* Longer NUTS reruns as above.
* The fixed-truth values, ablation subsets and convergence thresholds were chosen during the study.
* SBC was summarised per cell with a Kolmogorov-Smirnov threshold (files *_cells.csv).
* Git timestamps come from the author's build environment; they are not third-party
  pre-registration.

## References
Raue et al., Bioinformatics 25, 1923 (2009). Talts et al., arXiv:1804.06788 (2018).
Modrak et al., Bayesian Analysis (2023), arXiv:2211.02383. Raissi, Perdikaris, Karniadakis,
J. Comput. Phys. 378, 686 (2019). Yang, Meng, Karniadakis, J. Comput. Phys. 425, 109913 (2021).
