# Makefile for Data Quality at Scale Project (v2 Reproducibility Pipeline)
# Automates environment setup, full experiments (E1-E8), figures, registry, and LaTeX compilation.

PYTHON := .venv/Scripts/python.exe
TECTONIC := tools/tectonic.exe

.PHONY: all v2-experiments v2-figures v2-registry v2-qa v2-paper setup test clean

all: v2-figures v2-registry v2-qa v2-paper

setup:
	py -3.11 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -v tests/

# Individual Phase 1 Experiments
e1:
	$(PYTHON) tools/exp_e1_frontier.py

e2:
	$(PYTHON) tools/exp_e2_baselines.py

e3:
	$(PYTHON) tools/exp_e3_doseresponse.py

e4:
	$(PYTHON) tools/exp_e4_alarmgap.py

e5:
	$(PYTHON) tools/exp_e5_remediation.py

e6:
	$(PYTHON) tools/exp_e6_scaling.py

e7:
	$(PYTHON) tools/exp_e7_engine_fairness.py

e8:
	$(PYTHON) tools/exp_e8_natural.py

v2-experiments: e1 e2 e3 e4 e5 e6 e7 e8

# Phase 2 Figures Generation (Fig 1 through 7)
v2-figures:
	$(PYTHON) figures/fig1_pipeline.py
	$(PYTHON) figures/fig2_frontier.py
	$(PYTHON) figures/fig3_doseresponse.py
	$(PYTHON) figures/fig4_alarmgap.py
	$(PYTHON) figures/fig5_remediation.py
	$(PYTHON) figures/fig6_natural.py
	$(PYTHON) figures/fig7_scaling.py

# Phase 3 & 4 Results Registry & QA Gate
v2-registry:
	$(PYTHON) tools/build_registry.py

v2-qa: v2-registry
	$(PYTHON) tools/qa_verify_numbers.py

# Phase 5 Paper Compilation
v2-paper:
	$(TECTONIC) paper/main.tex

clean:
	rm -rf __pycache__ tests/__pycache__ paper/*.aux paper/*.log paper/*.out paper/*.bbl paper/*.blg
