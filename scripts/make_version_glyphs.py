#!/usr/bin/env python3
"""Write figures/version_glyphs.json, the outlines scripts/bump_version.py draws the logos' version label with.

Run once per font change, not per release: ``python3 scripts/make_version_glyphs.py Saira[wdth,wght].ttf``.
Needs fontTools (``pip install fonttools``) and Saira's variable font, OFL, from
https://github.com/google/fonts/tree/main/ofl/saira.  The label is Saira ExtraBold (wght 800, wdth 100) at
24 px, glyphs placed by their advances: that reproduces the logos' outlined "v1.0.1" exactly."""
import json
import sys
from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

CHARS = "v0123456789."
SIZE, AXES = 24, {"wght": 800, "wdth": 100}
LEFT, BASELINE = 452.65, 90.0             # where the label's "v" starts and its baseline, in the logos' units


def main(ttf: str) -> None:
    font = instantiateVariableFont(TTFont(ttf), AXES)
    glyphs, cmap, hmtx = font.getGlyphSet(), font.getBestCmap(), font["hmtx"]
    s = SIZE / font["head"].unitsPerEm
    b = BoundsPen(glyphs)
    glyphs[cmap[ord("v")]].draw(b)
    out = dict(font=f"Saira {AXES} at {SIZE} px", origin=[LEFT - b.bounds[0] * s, BASELINE], glyphs={})
    for c in CHARS:
        g = cmap[ord(c)]
        pen = SVGPathPen(glyphs, ntos=lambda v: f"{v:.3f}".rstrip("0").rstrip("."))
        glyphs[g].draw(TransformPen(pen, (s, 0, 0, -s, 0, 0)))   # origin (0, baseline), y down as in SVG
        out["glyphs"][c] = dict(advance=hmtx[g][0] * s, d=pen.getCommands())
    path = Path(__file__).resolve().parents[1] / "figures/version_glyphs.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
