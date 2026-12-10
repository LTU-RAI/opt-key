#!/usr/bin/env python3
"""Set opt-key's version everywhere it is written: ``python3 scripts/bump_version.py 0.2.2``.

The current version is read from pyproject.toml.  Every place below must hold it exactly once, or nothing is
written: a place that moved or was edited by hand shows up here, not as a stale version in a release.
The logos' label stays outlined in the logo's font: ``<path id="version" data-version="X.Y.Z">``, drawn from
figures/version_glyphs.json (scripts/make_version_glyphs.py)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGOS = ("figures/logo_dark.svg", "figures/logo_light.svg")

#: file -> pattern holding the version as group "v"
PLACES = {
    "pyproject.toml": r'^version = "(?P<v>[^"]+)"$',
    "README.md": r'print\(optkey\.__version__\)"\n# (?P<v>\S+)$',
    "docs/installation.md": r'print\(optkey\.__version__\)"\n# (?P<v>\S+)$',
    **{f: r'<path id="version" data-version="(?P<v>[^"]+)"' for f in LOGOS},
}


def _num(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def label(text: str) -> str:
    """``text``'s outline in the logos' units: each glyph's path moved to its place."""
    table = json.loads((ROOT / "figures/version_glyphs.json").read_text())
    x, y = table["origin"]
    out = []
    for c in text:
        g = table["glyphs"][c]
        for cmd, args in re.findall(r"([A-Za-z])([^A-Za-z]*)", g["d"]):
            nums = [float(v) for v in re.findall(r"-?\d*\.?\d+", args)]
            if cmd == "H":
                nums = [v + x for v in nums]
            elif cmd == "V":
                nums = [v + y for v in nums]
            else:                                       # M L Q: x, y pairs
                nums = [v + (y if i % 2 else x) for i, v in enumerate(nums)]
            out.append(cmd + " ".join(_num(v) for v in nums))
        x += g["advance"]
    return "".join(out)


def bump(new: str) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+", new):
        sys.exit(f"bump_version: {new!r} is not X.Y.Z")
    old = re.search(PLACES["pyproject.toml"], (ROOT / "pyproject.toml").read_text(), re.M)["v"]
    out = {}
    for name, pattern in PLACES.items():
        text = (ROOT / name).read_text()
        hits = [m for m in re.finditer(pattern, text, re.M) if m["v"] == old]
        if len(hits) != 1:
            sys.exit(f"bump_version: {name}: {len(hits)} places hold {old}, expected 1; nothing written")
        m = hits[0]
        text = text[:m.start("v")] + new + text[m.end("v"):]
        if name in LOGOS:
            text = re.sub(r'(<path id="version"[^>]* d=")[^"]*"', lambda t: t[1] + label("v" + new) + '"', text)
        out[name] = text
    for name, text in out.items():
        (ROOT / name).write_text(text)
    print(f"{old} -> {new}: " + ", ".join(out))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    bump(sys.argv[1])
