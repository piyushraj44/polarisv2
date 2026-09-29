"""House style for anything the site can render.

Two rules, both enforceable and both previously broken by hand:

  * no em dashes, in any spelling,
  * every relative module import carries the asset version.

The second is not cosmetic. An ES module's own `import './charts.js'` is not
cache-busted by the version on the entry point, so a browser will serve a
stale imported module beside a fresh page. Fixes to the chart legend and the
scale bar shipped and stayed invisible for two rounds of review exactly this
way, which is worse than not shipping them: the page looks current.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"

RENDERABLE = sorted(
    [p for p in FRONTEND.glob("*.html")]
    + [p for p in (FRONTEND / "assets" / "js").glob("*.js")]
    + [p for p in (FRONTEND / "assets" / "css").glob("*.css")]
)

EM_DASH = re.compile(r"\u2014|&mdash;|&#8212;|&#x2014;", re.I)
IMPORT_RE = re.compile(r"from\s+'(\./[A-Za-z0-9_.-]+\.js)(\?v=[0-9a-f]+)?'")


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


@pytest.mark.parametrize("path", RENDERABLE, ids=_rel)
def test_no_em_dashes(path: Path):
    text = path.read_text(encoding="utf-8")
    hits = [
        f"{path.name}:{i}: {line.strip()[:90]}"
        for i, line in enumerate(text.splitlines(), 1)
        if EM_DASH.search(line)
    ]
    assert not hits, "em dashes are not house style:\n" + "\n".join(hits)


@pytest.mark.parametrize(
    "path", [p for p in RENDERABLE if p.suffix == ".js"], ids=_rel)
def test_module_imports_are_version_stamped(path: Path):
    text = path.read_text(encoding="utf-8")
    bare = [m.group(1) for m in IMPORT_RE.finditer(text) if not m.group(2)]
    assert not bare, (
        f"{path.name} imports {bare} without a ?v= stamp, so a browser can "
        f"serve a stale copy beside a freshly versioned page. "
        f"Run: python -m scripts.bump_assets")


def test_every_page_and_module_carries_the_same_version():
    """One stamp, or the guarantee is worthless."""
    versions = set()
    for path in RENDERABLE:
        text = path.read_text(encoding="utf-8")
        versions.update(re.findall(r"\?v=([0-9a-f]{8})", text))
    assert len(versions) <= 1, (
        f"mixed asset versions {sorted(versions)}; "
        f"run: python -m scripts.bump_assets")
