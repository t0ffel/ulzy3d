RUN := uv run ulzy3d
BUILD := build
SRC := $(wildcard src/ulzy3d/*.py src/ulzy3d/*/*.py)

.PHONY: all sketch plate soyombo soyombo-flat mixed export list test test-fast test-slicer clean

all: plate

## Print-ready 3MF for Bambu Lab P2S, all bracelets side by side:
## open in Bambu Studio, choose PLA, slice
plate: $(BUILD)/bracelets_p2s.3mf

$(BUILD)/bracelets_p2s.3mf: $(SRC)
	$(RUN) plate --out $@

## Run one sketch, sketches/SKETCH.py: make sketch SKETCH=soyombo_flat -> build/sketches/
sketch:
	@test -n "$(SKETCH)" || { echo "make sketch SKETCH=..., one of:" $(basename $(notdir $(wildcard sketches/*.py))); exit 1; }
	uv run python sketches/$(SKETCH).py

## Soyombo twist fidget, one 3MF for the P2S
soyombo: $(BUILD)/soyombo.3mf

$(BUILD)/soyombo.3mf: $(SRC)
	$(RUN) plate soyombo --out $@

## Flat Soyombo spinner, one 3MF for the P2S
soyombo-flat: $(BUILD)/soyombo_flat.3mf

$(BUILD)/soyombo_flat.3mf: $(SRC)
	$(RUN) plate soyombo_flat --out $@

## All bracelets and the Soyombo fidget on one P2S plate
mixed: $(BUILD)/mixed_p2s.3mf

BRACELET_NAMES = $(shell uv run python -c "from ulzy3d.bracelets import BRACELETS; print(*BRACELETS)")

$(BUILD)/mixed_p2s.3mf: $(SRC)
	$(RUN) plate $(BRACELET_NAMES) soyombo --out $@

## STL + STEP per bracelet; for other pieces: uv run ulzy3d export NAME
export: $(SRC)
	$(RUN) export --dir $(BUILD)

list:
	$(RUN) list

## make test JOBS=4 -> fewer parallel workers; JOBS=0 -> one process
JOBS ?= 6
test:
	uv run pytest -n $(JOBS)

## Without the tests marked slow (heavy geometry): a quick check while editing
test-fast:
	uv run pytest -n $(JOBS) -m "not slow"

## Slice the plates with headless OrcaSlicer / Bambu Studio and check the G-code
test-slicer:
	uv run pytest --slicer tests/test_slicer.py -rxX

clean:
	rm -rf $(BUILD)
