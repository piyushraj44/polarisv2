"""In-memory voyage sessions.

Voyage execution state - the active route, a pending proposal, the event
history - lives here for the life of the server process. The existing
`voyages` table has no columns for any of it, and persisting it would mean a
schema migration for what is, in this system, a simulation session. A
restart therefore ends every voyage, which the API states.

Bounded so a long-running demo cannot grow without limit: the least recently
touched voyage is dropped first.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict

from polaris.voyage.engine import Voyage

MAX_VOYAGES = 256

_VOYAGES: "OrderedDict[str, Voyage]" = OrderedDict()
_LOCK = threading.RLock()


def new_id() -> str:
    return f"VY-{uuid.uuid4().hex[:12]}"


def put(voyage: Voyage) -> None:
    with _LOCK:
        _VOYAGES[voyage.voyage_id] = voyage
        _VOYAGES.move_to_end(voyage.voyage_id)
        while len(_VOYAGES) > MAX_VOYAGES:
            _VOYAGES.popitem(last=False)


def get(voyage_id: str) -> Voyage | None:
    with _LOCK:
        voyage = _VOYAGES.get(voyage_id)
        if voyage is not None:
            _VOYAGES.move_to_end(voyage_id)
        return voyage


def lock_for(voyage: Voyage) -> threading.RLock:
    """The lock that serialises changes to ONE voyage.

    Two requests racing to advance the same voyage would interleave its
    clock, so each voyage's mutations are serialised. Different voyages are
    not: a single global lock let one long simulation - a fortnight sailed in
    one request, or one abandoned by a client that went away - hold up every
    other voyage on the server, including a navigator's console.
    """
    with _LOCK:
        lk = getattr(voyage, "_store_lock", None)
        if lk is None:
            lk = threading.RLock()
            voyage._store_lock = lk
        return lk


def clear() -> None:
    with _LOCK:
        _VOYAGES.clear()
