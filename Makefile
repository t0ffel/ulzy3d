# Figures are the folders in figures/. None is built or tested unless named:
#   make figure FIG=soyombo_twist      make test FIG="bracelet_meander bracelet_spiral"
RUN := uv run ulzy3d
JOBS ?= 6
PYTEST = uv run pytest -n $(JOBS) $(if $(FAST),-m "not slow")

MODELS := $(patsubst figures/%/model.py,%,$(wildcard figures/*/model.py))
DESIGNS := $(patsubst figures/%/design.py,%,$(wildcard figures/*/design.py))
SKETCHES := $(patsubst figures/%/sketch.py,%,$(wildcard figures/*/sketch.py))
FIG ?=
# $(call named,LIST): stops unless FIG names one or more of LIST
named = $(if $(strip $(FIG)),,$(error FIG=... is missing, one or more of: $(1)))$(if \
	$(filter-out $(1),$(FIG)),$(error no $(filter-out $(1),$(FIG)), choose from: $(1)))

.PHONY: help list figure export render sketch solve test test-engine test-all test-fast test-slicer clean

## This list
help:
	@awk '/^## /{d = substr($$0, 4); next} /^[a-z-]+:/ && d {sub(":.*", ""); printf "  make %-13s %s\n", $$0, d} {d = ""}' Makefile
	@echo "FIG is one or more of: $(MODELS)"

## Every figure and its size
list:
	$(RUN) list

## FIG=...: print-ready 3MF for the Bambu Lab P2S, build/FIG/FIG.3mf; several share one plate
figure:
	$(call named,$(MODELS))$(RUN) plate $(FIG)

## FIG=...: STL, in build/FIG/
export:
	$(call named,$(MODELS))$(RUN) export $(FIG)

## FIG=...: picture, build/FIG/FIG.png
render:
	$(call named,$(MODELS))$(RUN) render $(FIG)

## FIG=...: run the sketch, figures/FIG/sketch.py; output in build/FIG/
sketch:
	$(call named,$(SKETCHES))$(foreach f,$(FIG),uv run python figures/$(f)/sketch.py &&) true

## FIG=...: solve the figure's design, print why and each number's room, write its solved.lock
solve:
	$(call named,$(DESIGNS))$(foreach f,$(FIG),uv run python -c "from figures.$(f).design import DESIGN as D; s = D.solve(); print(s.explain(room=True)); s.write_lock()" &&) true

## FIG=...: the figure's own tests and the checks every figure must pass
test:
	$(call named,$(MODELS))$(PYTEST) checks $(FIG:%=figures/%) $(FIG:%=--figure=%)

## The engine alone
test-engine:
	$(PYTEST) tests

## Engine and every figure: before merging a change to the engine (JOBS=4: fewer workers)
test-all:
	$(PYTEST)

## test-all without the slow geometry tests; FAST=1 does that for the other test targets
test-fast:
	$(MAKE) test-all FAST=1

## Slice with headless OrcaSlicer / Bambu Studio, check the G-code; FIG=...: only these figures
test-slicer:
	uv run pytest --slicer -rxX checks/test_sliced_figures.py \
		$(if $(FIG),$(call named,$(MODELS))$(FIG:%=--figure=%),tests/test_slicer.py)

## Delete build/
clean:
	rm -rf build
