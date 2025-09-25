PY=python
VENV=.venv
PIP=$(VENV)/bin/pip
PYBIN=$(VENV)/bin/python

setup:
	python3 -m venv $(VENV)
	. $(VENV)/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

station-start:
	. $(VENV)/bin/activate && moondream-station start 2020

station-stop:
	. $(VENV)/bin/activate && moondream-station stop || true

station-health:
	$(PYBIN) scripts/check_station.py

train:
	$(PYBIN) train.py --config configs/default.yaml

eval:
	$(PYBIN) eval.py --config configs/default.yaml
