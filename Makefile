PY := uv run python
BUILD := build

.PHONY: all p2s bracelet1 bracelet2 test clean

all: bracelet1 bracelet2 p2s

## Print-ready 3MF for Bambu Lab P2S: open in Bambu Studio, choose PLA, slice
p2s: $(BUILD)/bracelet1_p2s.3mf $(BUILD)/bracelet2_p2s.3mf

$(BUILD)/bracelet1_p2s.3mf: bracelet1.py chain.py bambu.py
	$(PY) bambu.py bracelet1 --out $@

$(BUILD)/bracelet2_p2s.3mf: bracelet2.py bracelet1.py chain.py bambu.py
	$(PY) bambu.py bracelet2 --out $@

## STL + STEP (no viewer)
bracelet1: $(BUILD)/bracelet1.stl

$(BUILD)/bracelet1.stl $(BUILD)/bracelet1.step &: bracelet1.py chain.py
	@mkdir -p $(BUILD)
	$(PY) bracelet1.py --no-show --out $(BUILD)/bracelet1

bracelet2: $(BUILD)/bracelet2.stl

$(BUILD)/bracelet2.stl $(BUILD)/bracelet2.step &: bracelet2.py bracelet1.py chain.py
	@mkdir -p $(BUILD)
	$(PY) bracelet2.py --no-show --out $(BUILD)/bracelet2

test:
	uv run pytest

clean:
	rm -rf $(BUILD)
