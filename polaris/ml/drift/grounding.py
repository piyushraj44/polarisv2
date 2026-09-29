"""Bayesian inference of whether an iceberg is grounded or free-drifting.

The problem
-----------
Roughly half the BYU/NIC catalogue is aground at any time. D15A has sat in
Prydz Bay for years; B09B grounded on the Mertz Glacier bank and closed
Commonwealth Bay, which is what trapped the Akademik Shokalskiy. A grounded
berg is pinned to the seabed, so the steady-state air/water force balance
simply does not apply to it: the drag terms are balanced by a normal force
from the bed that the model does not represent.

Until now the pipeline applied the force balance to every berg regardless and
relied on the learned residual to cancel it back out for the grounded ones.
That worked tolerably while the ocean current was a weak analytic field. When
ORAS5 replaced it with real currents the physics term got stronger and more
structured, so there was more spurious drift to cancel, and grounded-berg
error rose 24% in ADE and 34% in FDE even as mobile-berg error improved.

Cancelling a term you should not have added is the wrong architecture. This
module infers whether the term applies at all.

The model
---------
A two-state hidden Markov model over the latent regime

    S_t in {GROUNDED, FREE}

observed through the berg's daily displacement speed. Grounding is genuinely
a hidden state: we never observe it, we only see that the berg did or did not
move, and a free berg can sit nearly still for days in slack current while a
grounded one can show apparent motion purely from fix error.

Emission. Zero-inflated Rayleigh. 51% of the daily speeds in this catalogue
are *exactly* zero, because BYU/NIC repeats the previous position when a berg
is not re-detected, so the observation is a point mass at zero mixed with a
continuous part:

    P(v = 0 | s)  = q_s
    p(v > 0 | s)  = (1 - q_s) * (v / sigma_s^2) exp(-v^2 / (2 sigma_s^2))

A displacement magnitude under isotropic fix error is Rayleigh distributed,
which covers the positive part; the atom at zero is an artefact of the
detection process and has to be modelled as one. A plain Rayleigh cannot,
since its density vanishes at v = 0, and EM then drives the grounded scale to
~7e-06 m/s chasing that atom and returns 5-day regime runs for bergs that
stay aground for years.

Both q_s and sigma_s are fitted per state. Using this rather than a threshold
is what lets the model say "this 2 km/day step is weak evidence" instead of
forcing a hard call.

Transition. A 2x2 matrix whose off-diagonals are the breakout and grounding
rates. Both are small, which is the point: grounding is persistent, so a
single anomalous step should not flip the state. That persistence is exactly
what a per-day threshold test cannot express.

Everything is fitted by Baum-Welch on real tracks. No threshold is chosen by
hand, including the one that used to define `frac_static_14d`.

Use at forecast time
--------------------
`filter_p_free` runs the forward recursion only, so the probability at day t
conditions on observations up to t and never on the future. That keeps it
usable operationally and keeps it out of the leakage category. The smoothed
posterior exists too but is used only for fitting.

The output is a probability, not a label, and it is applied as a gate on the
physics term rather than as a switch:

    u_physics_effective = P(FREE | history) * u_physics

so a berg the model is unsure about gets a partial force balance rather than
an arbitrary all-or-nothing decision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from polaris.logging_conf import get_logger

log = get_logger(__name__)

GROUNDED, FREE = 0, 1

# Speeds below this are treated as numerically zero when evaluating the
# Rayleigh density, which has a log(v) term.
MIN_SPEED_MS = 1e-5

# Fitting controls.
MAX_EM_ITERATIONS = 60
EM_TOLERANCE = 1e-6

# Starting split used only to initialise EM. Baum-Welch moves both scales
# away from here; it is a seed, not a decision.
INIT_SPLIT_MS = 0.02

FILENAME = "grounding_hmm.json"


@dataclass(frozen=True)
class GroundingHMM:
    """Fitted two-state regime model. Speeds in m/s."""

    sigma_grounded_ms: float
    sigma_free_ms: float
    zero_prob: np.ndarray        # [2], P(exact zero displacement | state)
    trans: np.ndarray            # [2, 2], row = from-state
    prior: np.ndarray            # [2]
    n_tracks: int = 0
    n_observations: int = 0
    log_likelihood: float = 0.0
    fitted: bool = False

    # -- emission -----------------------------------------------------------
    def _rayleigh_logpdf(self, speeds: np.ndarray) -> np.ndarray:
        """Zero-inflated log emission under each state. Returns [n, 2].

        Exact zeros take log(q_s); positive speeds take
        log(1 - q_s) plus the Rayleigh log density.
        """
        v = np.asarray(speeds, dtype=float)
        is_zero = v <= MIN_SPEED_MS
        vp = np.maximum(v, MIN_SPEED_MS)
        out = np.empty((len(v), 2), dtype=float)
        for j, sigma in enumerate((self.sigma_grounded_ms, self.sigma_free_ms)):
            s2 = max(sigma, 1e-9) ** 2
            q = float(np.clip(self.zero_prob[j], 1e-6, 1.0 - 1e-6))
            cont = (np.log(1.0 - q) + np.log(vp) - np.log(s2)
                    - 0.5 * vp * vp / s2)
            out[:, j] = np.where(is_zero, np.log(q), cont)
        return out

    def _emission(self, speeds: np.ndarray) -> np.ndarray:
        """Normalised emission likelihoods, [n, 2]. Scaled for stability."""
        lp = self._rayleigh_logpdf(speeds)
        lp -= lp.max(axis=1, keepdims=True)
        return np.exp(lp)

    # -- causal inference ---------------------------------------------------
    def filter_p_free(self, speeds) -> np.ndarray:
        """P(S_t = FREE | v_1..t) for each step. Forward recursion only.

        Causal by construction, so a value at day t never sees day t+1. This
        is the quantity used as a feature and as the physics gate.
        """
        speeds = np.atleast_1d(np.asarray(speeds, dtype=float))
        n = len(speeds)
        if n == 0:
            return np.empty(0)

        b = self._emission(speeds)
        alpha = np.empty((n, 2))
        a = self.prior * b[0]
        alpha[0] = a / max(a.sum(), 1e-300)
        for t in range(1, n):
            a = (alpha[t - 1] @ self.trans) * b[t]
            total = a.sum()
            alpha[t] = a / total if total > 0 else np.array([0.5, 0.5])
        return alpha[:, FREE]

    def p_free_now(self, speeds) -> float:
        """The single most recent P(FREE), or the prior if there is no history."""
        speeds = np.atleast_1d(np.asarray(speeds, dtype=float))
        if speeds.size == 0:
            return float(self.prior[FREE])
        return float(self.filter_p_free(speeds)[-1])

    # -- persistence --------------------------------------------------------
    def as_dict(self) -> dict:
        return {
            "sigma_grounded_ms": round(self.sigma_grounded_ms, 8),
            "sigma_free_ms": round(self.sigma_free_ms, 8),
            "zero_prob": [round(x, 8) for x in self.zero_prob.tolist()],
            "trans": [[round(x, 8) for x in row] for row in self.trans.tolist()],
            "prior": [round(x, 8) for x in self.prior.tolist()],
            "n_tracks": self.n_tracks,
            "n_observations": self.n_observations,
            "log_likelihood": round(self.log_likelihood, 4),
            "fitted": self.fitted,
            "breakout_rate_per_day": round(float(self.trans[GROUNDED, FREE]), 6),
            "grounding_rate_per_day": round(float(self.trans[FREE, GROUNDED]), 6),
            "expected_grounded_run_days": round(
                1.0 / max(float(self.trans[GROUNDED, FREE]), 1e-9), 1),
            "expected_free_run_days": round(
                1.0 / max(float(self.trans[FREE, GROUNDED]), 1e-9), 1),
        }

    def save(self, directory) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / FILENAME).write_text(json.dumps(self.as_dict(), indent=2),
                                  encoding="utf-8")

    @classmethod
    def load(cls, directory) -> "GroundingHMM | None":
        path = Path(directory) / FILENAME
        if not path.exists():
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            sigma_grounded_ms=float(d["sigma_grounded_ms"]),
            sigma_free_ms=float(d["sigma_free_ms"]),
            zero_prob=np.asarray(d.get("zero_prob", [0.9, 0.1]), dtype=float),
            trans=np.asarray(d["trans"], dtype=float),
            prior=np.asarray(d["prior"], dtype=float),
            n_tracks=int(d.get("n_tracks", 0)),
            n_observations=int(d.get("n_observations", 0)),
            log_likelihood=float(d.get("log_likelihood", 0.0)),
            fitted=bool(d.get("fitted", True)),
        )


# ------------------------------------------------------------- fitting ---
def _forward_backward(hmm: GroundingHMM, speeds: np.ndarray):
    """Scaled forward-backward. Returns (gamma, xi_sum, loglik)."""
    n = len(speeds)
    b = hmm._emission(speeds)
    A = hmm.trans

    alpha = np.zeros((n, 2))
    scale = np.zeros(n)

    a = hmm.prior * b[0]
    scale[0] = max(a.sum(), 1e-300)
    alpha[0] = a / scale[0]
    for t in range(1, n):
        a = (alpha[t - 1] @ A) * b[t]
        scale[t] = max(a.sum(), 1e-300)
        alpha[t] = a / scale[t]

    beta = np.zeros((n, 2))
    beta[-1] = 1.0
    for t in range(n - 2, -1, -1):
        beta[t] = (A @ (b[t + 1] * beta[t + 1])) / scale[t + 1]

    gamma = alpha * beta
    gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)

    xi_sum = np.zeros((2, 2))
    for t in range(n - 1):
        m = (alpha[t][:, None] * A) * (b[t + 1] * beta[t + 1])[None, :]
        xi_sum += m / max(m.sum(), 1e-300)

    return gamma, xi_sum, float(np.log(scale).sum())


def fit_grounding_hmm(speed_sequences: list[np.ndarray],
                      max_iter: int = MAX_EM_ITERATIONS) -> GroundingHMM:
    """Baum-Welch on per-berg daily speed sequences.

    Every parameter here is estimated: the two Rayleigh scales, the
    transition matrix and the initial distribution. `INIT_SPLIT_MS` only
    seeds the first iteration.
    """
    seqs = [np.asarray(s, dtype=float) for s in speed_sequences
            if np.asarray(s).size >= 3]
    if not seqs:
        raise ValueError("No usable speed sequences for the grounding HMM.")

    allv = np.concatenate(seqs)
    allv = allv[np.isfinite(allv)]
    slow, fast = allv[allv < INIT_SPLIT_MS], allv[allv >= INIT_SPLIT_MS]

    def rayleigh_sigma(v, fallback):
        v = v[np.isfinite(v)]
        if v.size < 5:
            return fallback
        return float(np.sqrt(np.mean(v ** 2) / 2.0))

    hmm = GroundingHMM(
        sigma_grounded_ms=rayleigh_sigma(slow[slow > MIN_SPEED_MS], 0.005),
        sigma_free_ms=rayleigh_sigma(fast, 0.06),
        zero_prob=np.array([0.90, 0.10]),
        trans=np.array([[0.97, 0.03], [0.05, 0.95]]),
        prior=np.array([0.5, 0.5]),
    )

    prev_ll = -np.inf
    for iteration in range(max_iter):
        num_sig = np.zeros(2)
        den_sig = np.zeros(2)
        zero_acc = np.zeros(2)
        all_acc = np.zeros(2)
        trans_acc = np.zeros((2, 2))
        prior_acc = np.zeros(2)
        total_ll = 0.0

        for seq in seqs:
            gamma, xi_sum, ll = _forward_backward(hmm, seq)
            total_ll += ll
            prior_acc += gamma[0]
            trans_acc += xi_sum
            pos = seq > MIN_SPEED_MS
            zero_acc += gamma[~pos].sum(axis=0)
            all_acc += gamma.sum(axis=0)
            if pos.any():
                v = seq[pos]
                num_sig += (gamma[pos] * (v ** 2)[:, None]).sum(axis=0)
                den_sig += gamma[pos].sum(axis=0)

        # Zero-inflation MLE: q_s = responsibility-weighted share of exact
        # zeros. Rayleigh MLE on the positive part only:
        #   sigma^2 = sum(w v^2) / (2 sum w)
        zero_prob = np.clip(zero_acc / np.maximum(all_acc, 1e-12), 1e-6, 1 - 1e-6)
        sig = np.sqrt(num_sig / np.maximum(2.0 * den_sig, 1e-12))
        trans = trans_acc / np.maximum(trans_acc.sum(axis=1, keepdims=True), 1e-300)
        prior = prior_acc / max(prior_acc.sum(), 1e-300)

        # Keep GROUNDED as the slower state so the labels never swap on us.
        # Keep GROUNDED as the state that sits still more often. Ordering by
        # zero-probability is more robust than by scale, because the scale of
        # the grounded state is estimated from very few positive samples.
        if zero_prob[GROUNDED] < zero_prob[FREE]:
            sig = sig[::-1]
            zero_prob = zero_prob[::-1]
            trans = trans[::-1, ::-1]
            prior = prior[::-1]

        hmm = GroundingHMM(sigma_grounded_ms=float(sig[GROUNDED]),
                           sigma_free_ms=float(sig[FREE]),
                           zero_prob=zero_prob, trans=trans, prior=prior)

        if abs(total_ll - prev_ll) < EM_TOLERANCE * max(abs(prev_ll), 1.0):
            break
        prev_ll = total_ll

    hmm = GroundingHMM(
        sigma_grounded_ms=hmm.sigma_grounded_ms, sigma_free_ms=hmm.sigma_free_ms,
        zero_prob=hmm.zero_prob, trans=hmm.trans, prior=hmm.prior,
        n_tracks=len(seqs), n_observations=int(sum(len(s) for s in seqs)),
        log_likelihood=float(prev_ll), fitted=True,
    )
    log.info("Grounding HMM fitted on %d tracks / %d berg-days after %d EM steps: "
             "P(zero)=%.3f/%.3f sigma=%.5f/%.5f m/s (grounded/free), "
             "breakout=%.4f/day, grounding=%.4f/day",
             hmm.n_tracks, hmm.n_observations, iteration + 1,
             hmm.zero_prob[GROUNDED], hmm.zero_prob[FREE],
             hmm.sigma_grounded_ms, hmm.sigma_free_ms,
             hmm.trans[GROUNDED, FREE], hmm.trans[FREE, GROUNDED])
    return hmm


def speed_sequences_from_tracks(tracks,
                                exclude_interpolated: bool = True
                                ) -> list[np.ndarray]:
    """Daily displacement speeds per berg, from an observed-track frame.

    Only genuinely consecutive days are used, so a gap never becomes a
    spuriously large one-day step.

    Interpolated fixes are dropped by default. Roughly 17% of the catalogue is
    filled across short gaps, and interpolation manufactures perfectly uniform
    motion that is not evidence about the berg's regime. Feeding it to the
    HMM would teach it that gap-filled stretches are free-drifting.
    """
    from polaris.grid import haversine_km

    out: list[np.ndarray] = []
    if exclude_interpolated and "is_interpolated" in tracks.columns:
        tracks = tracks[~tracks["is_interpolated"].astype(bool)]
    for _, grp in tracks.groupby("iceberg_id", sort=True):
        grp = grp.sort_values("date").reset_index(drop=True)
        lat = grp["lat"].to_numpy(dtype=float)
        lon = grp["lon"].to_numpy(dtype=float)
        days = grp["date"].to_numpy()
        speeds = []
        for i in range(len(grp) - 1):
            gap = (days[i + 1] - days[i]).days
            if gap != 1:
                continue
            km = float(haversine_km(lon[i], lat[i], lon[i + 1], lat[i + 1]))
            speeds.append(km * 1000.0 / 86400.0)
        if len(speeds) >= 3:
            out.append(np.asarray(speeds, dtype=float))
    return out
