"""The six syllables, as drawings, in reading order, and under each the same in Latin capitals.

Each is drawn against the circle `ring` about its middle, of half its height. To draw them anew:

    uv run --with fonttools --with uharfbuzz python figures/soyombo_mantra/letters.py TIBETAN.ttf LATIN.ttf

with Noto Serif Tibetan and Noto Sans, github.com/google/fonts, ofl/notoseriftibetan and ofl/notosans
(both SIL Open Font License). Heavy weights: at 10 mm the Tibetan's lines, and at 3.4 mm the Latin's, are
still as wide as a line of plastic.
"""
import sys
from pathlib import Path

from ulzy3d.drawings import svg_drawing

HERE = Path(__file__).with_name("letters")
TEXT = {"1_om": "ཨོཾ", "2_ma": "མ", "3_ni": "ཎི", "4_pa": "པ", "5_dme": "དྨེ", "6_hum": "ཧཱུྃ"}
LATIN = {"1_om": "OM", "2_ma": "MA", "3_ni": "NI", "4_pa": "PA", "5_dme": "DME", "6_hum": "HUM"}      # as spelt
CURVE = 8           # straight sides a curve is made of


def _contours(glyphs, name, dx, dy) -> list:
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    pen, done = DecomposingRecordingPen(glyphs), []
    glyphs[name].draw(pen)
    for op, pts in pen.value:
        if op == "moveTo":
            line = [pts[0]]
        elif op == "lineTo":
            line.append(pts[0])
        elif op == "qCurveTo":
            *offs, end = pts
            for i, (x, y) in enumerate(offs):
                ex, ey = end if i == len(offs) - 1 else ((x + offs[i + 1][0]) / 2, (y + offs[i + 1][1]) / 2)
                sx, sy = line[-1]
                for t in (k / CURVE for k in range(1, CURVE + 1)):
                    a, b, c = (1 - t) ** 2, 2 * t * (1 - t), t * t
                    line.append((a * sx + b * x + c * ex, a * sy + b * y + c * ey))
        elif op == "closePath":
            done.append([(x + dx, y + dy) for x, y in line])
        else:
            raise ValueError(f"{name}: {op} not read")
    return done


def draw(font_file: str, title: str, weight: int, texts: dict[str, str], ending: str = "") -> None:
    import uharfbuzz as hb
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    from io import BytesIO

    from manifold3d import CrossSection

    font, raw = instantiateVariableFont(TTFont(font_file), {"wght": weight}), BytesIO()
    font.save(raw)
    shaper, glyphs, order = hb.Font(hb.Face(raw.getvalue())), font.getGlyphSet(), font.getGlyphOrder()
    HERE.mkdir(exist_ok=True)
    for name, text in texts.items():
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(shaper, buf)
        x, lines = 0, []
        for g, p in zip(buf.glyph_infos, buf.glyph_positions):
            if not g.codepoint:
                raise ValueError(f"{name}: not in the font")
            lines += _contours(glyphs, order[g.codepoint], x + p.x_offset, p.y_offset)
            x += p.x_advance
        s = CrossSection([c[::-1] for c in lines])       # TrueType winds outlines clockwise
        x0, y0, x1, y1 = s.bounds()
        s = s.translate((-(x0 + x1) / 2, -(y0 + y1) / 2))
        w, h = (x1 - x0) / 2 + 40, (y1 - y0) / 2 + 40
        path = " ".join("M" + " L".join(f"{a:.1f},{-b:.1f}" for a, b in p) + " Z" for p in s.to_polygons())
        (HERE / f"{name}{ending}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-w:.0f} {-h:.0f} {2 * w:.0f} {2 * h:.0f}">\n'
            f"  <desc>{text}, from {title}, weight {weight}, SIL Open Font License. ring: about its "
            f"middle, half as wide as it is high.</desc>\n"
            f'  <circle id="ring" cx="0" cy="0" r="{(y1 - y0) / 2:.2f}" fill="none" stroke="#b00"/>\n'
            f'  <path id="outline" fill="#000" fill-rule="evenodd" d="{path}"/>\n</svg>\n')


if __name__ == "__main__":
    draw(sys.argv[1], "Noto Serif Tibetan", 900, TEXT)
    draw(sys.argv[2], "Noto Sans", 700, LATIN, "_latin")
else:
    SYLLABLES = tuple(svg_drawing(HERE / f"{k}.svg", pieces=None, holes=True) for k in TEXT)
    UNDER = tuple(svg_drawing(HERE / f"{k}_latin.svg", pieces=None, holes=True) for k in LATIN)
