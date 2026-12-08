PY := uv run python
BUILD := build

.PHONY: all p2s bracelet1 test clean

all: bracelet1 p2s

## Print-ready 3MF for Bambu Lab P2S: open in Bambu Studio, choose PLA, slice
p2s: $(BUILD)/bracelet1_p2s.3mf

$(BUILD)/bracelet1_p2s.3mf: bracelet1.py bambu.py
	$(PY) bambu.py bracelet1 --out $@

## STL + STEP (no viewer)
bracelet1: $(BUILD)/bracelet1.stl

$(BUILD)/bracelet1.stl $(BUILD)/bracelet1.step &: bracelet1.py
	@mkdir -p $(BUILD)
	$(PY) bracelet1.py --no-show --out $(BUILD)/bracelet1

test:
	uv run pytest

clean:
	rm -rf $(BUILD)
