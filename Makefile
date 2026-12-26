# Full reproduction takes several CPU-hours. Every step skips finished outputs,
# so delete results/raw and results/extras first to recompute from scratch.
.PHONY: test dev extras seir analyse all
test:
	python -m pytest -q tests
dev:
	python scripts/run.py --methods lap pl vi hmc pinn --scenarios dev
	python scripts/refit_hmc.py
extras:
	python scripts/extras.py
seir:
	python scripts/run.py --methods lap pl vi hmc pinn --scenarios seir
analyse:
	python scripts/check_solver.py
	python scripts/structural.py
	python scripts/analyse.py dev
	python scripts/analyse.py test
all: test dev extras seir analyse
