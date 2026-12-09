RUN := uv run buryad
BUILD := build
SRC := $(wildcard src/buryad/*.py)

.PHONY: all plate soyombo export list show show-% test clean

all: plate

## Print-ready 3MF for Bambu Lab P2S, all bracelets side by side:
## open in Bambu Studio, choose PLA, slice
plate: $(BUILD)/bracelets_p2s.3mf

$(BUILD)/bracelets_p2s.3mf: $(SRC)
	$(RUN) plate --out $@

## Soyombo twist fidget, one 3MF for the P2S
soyombo: $(BUILD)/soyombo.3mf

$(BUILD)/soyombo.3mf: $(SRC)
	$(RUN) soyombo --out $@

## STL + STEP per bracelet
export: $(SRC)
	$(RUN) export --dir $(BUILD)

list:
	$(RUN) list

## make show -> all bracelets in OCP CAD Viewer; make show-bracelet1 -> one;
## make show-soyombo -> the twist fidget
show:
	$(RUN) show

show-%:
	$(RUN) show $*

test:
	uv run pytest

clean:
	rm -rf $(BUILD)
