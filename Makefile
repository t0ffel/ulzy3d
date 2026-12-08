RUN := uv run buryad
BUILD := build
SRC := $(wildcard src/buryad/*.py)

.PHONY: all plate export list show-% test clean

all: plate

## Print-ready 3MF for Bambu Lab P2S, all bracelets side by side:
## open in Bambu Studio, choose PLA, slice
plate: $(BUILD)/bracelets_p2s.3mf

$(BUILD)/bracelets_p2s.3mf: $(SRC)
	$(RUN) plate --out $@

## STL + STEP per bracelet
export: $(SRC)
	$(RUN) export --dir $(BUILD)

list:
	$(RUN) list

## make show-bracelet1 -> OCP CAD Viewer
show-%:
	$(RUN) show $*

test:
	uv run pytest

clean:
	rm -rf $(BUILD)
