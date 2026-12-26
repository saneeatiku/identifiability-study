# When is mechanistic-model uncertainty honest?

A controlled comparison of interval methods for ODE parameters: profile likelihood,
NumPyro NUTS, Gaussian variational inference, MAP-Laplace and a PINN with Laplace
uncertainty, on identical priors, likelihoods and simulated data.

![Identifiability map](figures/identifiability_map.png)

## Main findings
1. **Passing averaged calibration does not mean identified.** NUTS covered about 94 % on
   average even for weakly informed parameters, yet at deliberately adverse true values its
   coverage for structurally unidentifiable parameters was mostly 0-30 %.
2. **Contraction alone can mislead.** A structurally unidentifiable parameter reached 0.96.
3. **Profile likelihood** was at or above nominal on average, conservative (open intervals)
   when information was missing.
4. **Mean-field VI** badly under-covered (about 14-32 % for nominal 95 %). Full-rank VI and
   PINN-Laplace under-covered too, PINN markedly on the held-out SEIR system.
5. **The planned one-number rule failed**: predicting Laplace failure from the Laplace sd
   gave AUC 0.61 on development systems and 0.21 on held-out SEIR.

Full tables, verdicts on each hypothesis and limitations: [docs/REPORT.md](docs/REPORT.md).

## Suggested workflow (not validated as a whole)
1. Check structural identifiability first (`scripts/structural.py`; seconds).
2. Profile each parameter. An open interval means: do not quote a finite one.
3. For Bayesian intervals use NUTS with diagnostics; repeat with a wider prior. If the
   interval widens with it, say that it is prior-driven.
4. Do not use mean-field VI or PINN-ensemble spread as intervals. Check a PINN against an
   exact-ODE solver before trusting its uncertainty.

## Reproduce
```bash
pip install -r requirements.txt
make test
make analyse          # rebuild tables and figures from the committed raw results
```
`make all` runs everything, but skips outputs that already exist. Delete `results/raw` and
`results/extras` to recompute. Data seeds are fixed; results may differ slightly across
machines and library versions.

## Layout
`src/idstudy/` methods, `scripts/` experiments and analysis, `results/` raw outputs and
tables, `figures/`, `PROTOCOL.md` (committed before the main runs), `ETHICS.md`.

Built with substantial AI assistance; see [ETHICS.md](ETHICS.md). MIT licence.
