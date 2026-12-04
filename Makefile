# GNU Make: use the local virtual environment, or override PYTHON with an executable path.
ifeq ($(OS),Windows_NT)
PYTHON ?= .venv/Scripts/python.exe
else
PYTHON ?= .venv/bin/python
endif

SEED ?= 7
FPS ?= 30
HOST ?= 127.0.0.1
PORT ?= 8765
DELAY ?= 1

.DEFAULT_GOAL := cem
.PHONY: cem evolutionary reinforcement current

cem evolutionary reinforcement:
	"$(PYTHON)" -m agents.cem_agent launch --agent "$@" --seed "$(SEED)" --fps "$(FPS)" --host "$(HOST)" --port "$(PORT)" --delay "$(DELAY)"

# Keep the previous command available.
current: cem
