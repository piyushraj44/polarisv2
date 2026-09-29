"""Stamp one content hash across every cache-busting marker in the frontend.

WHY THIS EXISTS
---------------
The pages already cache-busted their entry points with `?v=`. An ES module's
own `import './charts.js'` does not, so a browser would keep serving a
months-old copy of an imported module alongside a freshly versioned entry
point. The page then runs half of one version and half of another, looks
current, and quietly behaves like neither - which is worse than not updating
at all, because nothing about it looks wrong.

That is not hypothetical: fixes to the chart legend and the scale bar shipped
and stayed invisible for two rounds of review because `charts.js` and
`maps.js` were being served from cache.

So every relative import specifier carries the same `?v=` as the HTML, and
this script is the single place that rewrites them. The data snapshot the
pages fetch, `data/presentation.json`, is stamped the same way and counted in
the hash: it is fetched with a long-lived cache, so without a stamp a browser
that had opened the site before would keep showing the old numbers. Run it
after touching anything under `frontend/assets` or `frontend/data`:

    python -m scripts.bump_assets
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
ASSETS = FRONTEND / "assets"

PAGES = ("index.html", "console.html")

# Any relative module specifier, with or without an existing version.
IMPORT_RE = re.compile(r"(from\s+'\./[A-Za-z0-9_.-]+\.js)(\?v=[0-9a-f]+)?(')")
HREF_RE = re.compile(r"(assets/(?:js|css)/[A-Za-z0-9_.-]+\.(?:js|css))(\?v=[0-9a-f]+)?")
# The data snapshot's URL inside a module, and the snapshot itself.
DATA_RE = re.compile(r"(data/presentation\.json)(\?v=[0-9a-f]+)?")
DATA = FRONTEND / "data" / "presentation.json"


def content_hash() -> str:
    """One hash over every shipped asset, so any change moves the version."""
    h = hashlib.sha1()
    for path in sorted(ASSETS.rglob("*")):
        if path.is_file() and path.suffix in {".js", ".css"}:
            h.update(path.name.encode())
            # Strip existing stamps so the hash describes the CODE, not the
            # last stamp applied to it; otherwise every run moves the hash.
            text = path.read_text(encoding="utf-8")
            text = DATA_RE.sub(r"\1", IMPORT_RE.sub(r"\1\3", text))
            h.update(text.encode())
    if DATA.exists():
        h.update(DATA.read_bytes())
    return h.hexdigest()[:8]


def main() -> int:
    version = content_hash()
    touched = 0

    for path in sorted(ASSETS.rglob("*.js")):
        text = path.read_text(encoding="utf-8")
        stamped = IMPORT_RE.sub(rf"\1?v={version}\3", text)
        stamped = DATA_RE.sub(rf"\1?v={version}", stamped)
        if stamped != text:
            path.write_text(stamped, encoding="utf-8")
            touched += 1

    for name in PAGES:
        path = FRONTEND / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        stamped = HREF_RE.sub(rf"\1?v={version}", text)
        if stamped != text:
            path.write_text(stamped, encoding="utf-8")
            touched += 1

    print(f"asset version {version} stamped across {touched} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
