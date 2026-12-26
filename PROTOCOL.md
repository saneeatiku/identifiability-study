# Study protocol (written before the main runs; after a small timing pilot only)

## Question
When do profile-likelihood, NUTS, variational and PINN-based intervals for ODE parameters
attain nominal coverage, and when is a parameter not identified by the data at all?

"Honest" (operational): nominal coverage. "Informative": posterior much narrower than prior.
The two are measured separately.

## Design
* Development scenarios: SIR (2 rates), SIR + reporting fraction and seed, SIR + unknown
  susceptible fraction (structurally unidentifiable by construction), Lotka-Volterra
  (both species), Lotka-Volterra (prey only, unknown initial predator).
* Held-out scenario: SEIR. Not run until the rule of thumb is frozen and committed.
* Factors: noise sd {0.02, 0.1, 0.3} (log-normal, known) x window {short, medium, long};
  24 observations in every window.
* 100 prior-drawn data sets per cell (PINN: the first 40 of the same 100).
* Methods: MAP-Laplace, profile likelihood, full-rank and mean-field Gaussian VI,
  NumPyro NUTS, PINN with Gauss-Newton Laplace (physics sd 0.1).

## Metrics
* Coverage of 50 % and 95 % intervals; SBC-style uniformity of u = P(z < z_true)
  (for profile likelihood: the signed-root likelihood-ratio pivot).
* Contraction = 1 - posterior variance / prior variance (NUTS).
* Identification class per cell and parameter (median NUTS contraction):
  identified >= 0.9, weak 0.5-0.9, not identified < 0.5.
* Structural identifiability: numerical rank of the noise-free sensitivity matrix.
* Cheap-interval failure for one data set and parameter: 95 % width differs from NUTS by
  more than 25 %, or the centre differs by more than 0.25 NUTS sd.

## Hypotheses
* H1: in identified cells every likelihood-based method is within 0.95 +/- 0.05.
* H2: mean-field VI under-covers where parameters are strongly correlated.
* H3: Gaussian approximations (Laplace, VI, PINN-Laplace) depart from NUTS where
  identification is weak.
* H4: prior-averaged SBC can pass for unidentified parameters, while coverage at a
  fixed truth does not.
* H5: the local Laplace sd, computed once at the MAP, predicts cheap-interval failure.

## Rule of thumb: selection and test
A threshold on the Laplace posterior sd (prior-sd units) is chosen on development data only,
committed to git, and then evaluated unchanged on SEIR.

## Deviations
Recorded in docs/REPORT.md.
