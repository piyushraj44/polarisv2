/* ============================================================================
   POLARIS Operations Console

   The organising idea is TIME. A route is a line on a chart; a passage is a
   hull at a position at an hour, with icebergs somewhere else at that same
   hour and a position uncertainty that grows the further ahead you look. The
   clock at the bottom of the chart is the hull's own position in the passage,
   not a forecast-lead slider, and everything on screen follows it:

     * the vessel slides along its chosen corridor
     * each iceberg drifts along its forecast track
     * each iceberg's credible radii swell with lead time, and contract on
       days it was re-sighted
     * the sea-ice field switches to the forecast lead matching that hour
     * conflicts are reported as CPA and TCPA, the way a bridge works

   Everything here comes from the API. The diagnostics drawer behind the gear
   shows every call made, so the panels can be shown to be live rather than
   fixtures, without putting that in a sailor's eyeline.
   ========================================================================= */

import {
  api, loadSnapshot, xyToLonLat, haversineKm, initThemeToggle, onThemeChange,
  fmt, fmtDate, riskBand, riskColorCss, cssVar, el, clamp,
} from './lib.js?v=e7b34e10';
import { PolarMap, ANTARCTIC_BOUNDS, boundsAround } from './maps.js?v=e7b34e10';
import { iceLegend } from './charts.js?v=e7b34e10';

/* ----------------------------------------------------------------- state */
const S = {
  live: false,
  snapshot: null,
  places: [],
  vessels: [],
  vessel: null,
  from: null, to: null,          // selected places (may be null for map clicks)
  origin: null, destination: null,
  arm: 'origin',
  depDate: null,
  tolerance: 0.20,
  usePosterior: true,
  view: 'chart',
  radarKm: 450,

  field: null,                   // sea-ice field currently drawn
  fieldLead: -1,                 // which lead day that field is
  hazard: null,                  // gridded iceberg probability
  bergs: [],                     // catalogue positions at departure

  options: [], selected: null,
  conflicts: [], totalHours: 0,

  // The berg-avoidance corridor, and the gate that stops a passage being
  // flown through a berg. `avoid` is fetched as soon as a conflict reaches
  // caution, so the safer line is already on the chart BEFORE the hull
  // reaches the danger rather than being offered at the moment it arrives.
  avoid: null,                   // verified clear route, or a refusal
  avoidBusy: false,
  override: false,               // master has accepted a warning, on the record

  // Bergs the master has explicitly chosen to continue past. Monitoring does
  // not stop for these again - a console that re-asks the same question every
  // few minutes is one whose alerts get dismissed reflexively - but it keeps
  // watching them, and any OTHER berg that comes up raises a fresh decision.
  acked: [],
  // Bergs a diversion has already routed clear of. /routes/avoid guarantees
  // the new track is outside the SAFETY ZONE, but the alert also fires at
  // caution, which is 1.5x that zone - so a correctly diverted route would
  // come back still raising a banner for the very berg it had just cleared,
  // and Divert could never dismiss its own alert. These bergs stop raising a
  // caution; if one comes back INSIDE its safety zone it alerts again, which
  // is the case that actually matters.
  diverted: [],
  // The track that was being followed before a diversion, kept so the chart
  // can show what was given up as well as what replaced it. It is drawn, not
  // offered: the diversion itself is the only route option it leaves behind.
  supersededRoute: null,

  clock: 0,                      // hours into the passage
  playing: false,

  layers: { ice: true, hazard: true, rings: true, bergs: true, route: true,
            graticule: true },
};

const DEFAULT_DEPARTURE = '2023-09-15';
const PROFILE_TOKEN = { SAFETY_FIRST: '--route-safe', BALANCED: '--route-bal',
                        SPEED_FIRST: '--route-fast' };
const SEVERITY_TOKEN = { info: '--cf-info', caution: '--cf-caution',
                         warning: '--cf-warning', critical: '--cf-critical' };
/** Resolved chart colours. Read through these, never a literal: the ramps
    differ per theme because a hue tuned for a near-black chart disappears on
    a pale one. */
const routeColour = (profile) => cssVar(PROFILE_TOKEN[profile] || '--route-bal',
  '#4ea8ff');
const severityColour = (sev) => cssVar(SEVERITY_TOKEN[sev] || '--cf-info',
  '#67c9ff');
const PROFILE_LABEL = { SAFETY_FIRST: 'Safest', BALANCED: 'Balanced',
                        SPEED_FIRST: 'Fastest' };
const PROFILE_WHY = { SAFETY_FIRST: 'risk 70 / fuel 20 / time 10',
                      BALANCED: 'risk 40 / fuel 30 / time 30',
                      SPEED_FIRST: 'risk 20 / fuel 20 / time 60' };

/* ------------------------------------------------------- Polar Code RIO
   IMO POLARIS (MSC.1/Circ.1519) along a route, as the API computes it on the
   ice the hull meets at arrival time. A label in the selected route's
   assessment, never a gate: the circular calls POLARIS a decision support
   tool, not a "Go/No Go" tool. On a rerouted route it is the route ahead of
   the ship. */
const PC_TOKEN = { normal: '--ok', elevated: '--caution', special: '--alert' };
const PC_SHORT = { normal: 'normal operation', elevated: 'elevated risk',
                   special: 'special consideration' };
const attrText = (s) => String(s).replace(/&/g, '&amp;').replace(/"/g, '&quot;')
  .replace(/</g, '&lt;');
const signedRio = (v) => (v > 0 ? '+' : '') + fmt(v, 1);

/* ----------------------------------------------------------------- CO2
   Beside every fuel figure. The API's `co2_tonnes` is the fuel figure times
   the IMO factor for gas oil; the console only formats it. */
const CO2_NOTE = 'CO₂ from the fuel burned: fuel × 3.206, the IMO factor for '
  + 'gas oil (MEPC.364(79)). Heavy fuel oil is banned south of 60°S (MARPOL '
  + 'Annex I, regulation 43).';

/** A signed figure, e.g. "+0.5". One that rounds to zero reads "0.0", never "-0.0". */
function signedFig(v, digits = 0) {
  if (v === null || v === undefined || !isFinite(v)) return '-';
  const r = Number(Number(v).toFixed(digits));
  return (r > 0 ? '+' : r < 0 ? '-' : '') + fmt(Math.abs(r), digits);
}

/** A diversion's price: distance, fuel and its CO2, and time. */
function costLine(dD, dF, dC, dH) {
  return `${signedFig(dD, 0)} km &middot; ${signedFig(dF, 1)} t fuel &middot; `
    + `${signedFig(dC, 1)} t CO₂ &middot; ${dH >= 0 ? '+' : '-'}${fmtDur(dH)}`;
}

function polarCode(o) {
  const pc = o?.polar_code;
  return pc && pc.rio_min !== null && pc.rio_min !== undefined ? pc : null;
}

function polarCodeTip(pc) {
  return `${pc.method}. ${pc.level_label} (Table 1.1), `
    + `${pc.ice_class_row} row. ${pc.assumption}`;
}

/* ------------------------------------------------------- route checks
   Three more readings of a route, all at the times the hull gets there,
   each from the API: the way back to the open sea, the calibrated chance of
   ice above the hull's limit, and the particle stress test against drifting
   bergs. Shown once, for the selected route; none of them blocks a route. */
const pct = (p) => (p < 0.005 ? 'under 1%' : `${Math.round(p * 100)}%`);

function routeChecks(o) {
  const out = [];
  const tone = (t) => cssVar(t, '#9fb3c8');
  const e = o?.escape;
  if (e && e.assessed_km > 0) {
    let v, t;
    if (e.cut_off) {
      v = `cut off at T+${fmt(e.first_cut_off.at_hours, 0)} h`; t = '--alert';
    } else if ((e.longest_hours ?? 0) >= e.cap_hours) {
      v = `up to ${fmtDur(e.longest_hours)}`; t = '--caution';
    } else {
      v = `within ${fmtDur(Math.max(e.longest_hours ?? 0, 0))}`; t = '--ok';
    }
    out.push({ label: 'Way back to open sea', value: v, colour: tone(t),
      tip: `${e.method} Cut off means no such water leads back, on the forecast `
        + `for that hour; the final approach to the destination is not counted.` });
  }
  const r = o?.ice_risk;
  if (r && r.available) {
    const w = r.worst;
    const p = w && w.how === 'forecast' ? w.p : 0;
    const t = p >= 0.5 ? '--alert' : p >= 0.2 ? '--caution' : '--ok';
    out.push({ label: 'Ice above hull limit', colour: tone(t),
      value: p < 0.005 ? 'under 1% on every leg'
        : `${pct(p)} at worst · ${fmt(r.expected_km_above, 0)} km expected`,
      tip: `The chance the ice is above this hull's ${Math.round(r.limit * 100)}% `
        + `limit where the ship will be. ${r.method} Fitted ${r.fitted_on[0]} to `
        + `${r.fitted_on[1]}; scored on ${r.scored_on[0]} to ${r.scored_on[1]}, where `
        + `its stated chances held to within ${fmt(r.test_worst_reliability_gap * 100, 0)} `
        + `points at this limit.` });
  }
  const s = o?.stress;
  if (s) {
    const f = s.fragility || 0;
    const drifting = (s.bergs || []).filter((b) => b.sampled).length;
    const t = f > 0.15 ? '--alert' : f > 0.05 ? '--caution' : '--ok';
    // The share itself, whatever it is: with no drifting berg near the
    // route none of any cloud meets the ship, and the tip says why.
    out.push({ label: 'Berg stress test', colour: tone(t),
      value: `${pct(f)}${drifting && s.worst ? ` (${s.worst})` : ''}`,
      tip: `${s.method} Buffer: ${s.buffer_rule}. Not a probability of collision.`
        + (drifting ? '' : (s.bergs || []).length
          ? ' No drifting berg is near this route; grounded bergs are held by their keep-out.'
          : ' No tracked berg is near this route.') });
  }
  return out;
}

/* ------------------------------------------------------- the assessment
   The selected route, assessed once, beside the corridors rather than on
   every card: its IMO POLARIS outcome and the three route checks above. */
function assessmentRows(o) {
  const pc = polarCode(o);
  const rows = pc ? [{
    label: `Polar Code RIO${o.rerouted ? ' ahead' : ''}`,
    value: `${signedRio(pc.rio_min)} · ${PC_SHORT[pc.level] || pc.level_label}`,
    colour: cssVar(PC_TOKEN[pc.level] || '--faint', '#9fb3c8'),
    tip: `${polarCodeTip(pc)} Read on the forecast ice at arrival.`,
  }] : [];
  return rows.concat(routeChecks(o));
}

function renderAssessment() {
  const pane = document.getElementById('assessPane');
  if (!pane) return;
  const o = S.selected;
  const rows = o ? assessmentRows(o) : [];
  pane.hidden = !rows.length;
  if (!rows.length) return;
  const who = document.getElementById('assessRoute');
  who.textContent = routeLabel(o);
  who.style.color = o.profile === 'ADVISORY' ? severityColour('critical')
    : routeColour(o.profile);
  document.getElementById('assessRows').innerHTML = rows.map((c) =>
    `<span title="${attrText(c.tip)}">${c.label}</span>`
    + `<b style="color:${c.colour}" title="${attrText(c.tip)}">${c.value}</b>`).join('');
}

/* -------------------------------------------------- fuel and CO2 saved
   What a corridor saves against the conventional passage (planned on the
   seasonal average, sailed into the ice that verified). The API states it
   for every planned option. A rerouted route's totals come from the voyage
   engine, so its saving is the same subtraction `baseline.saving_against`
   makes, on the API's baseline and the route's own whole-voyage totals. */
function savingOf(o) {
  const sv = o?.saving || {};
  if (sv.available) {
    return { fuel: sv.fuel_saved_tonnes, co2: sv.co2_saved_tonnes, pct: sv.fuel_saved_pct };
  }
  const b = S._payload?.baseline;
  if (o?.rerouted && b?.available && Number.isFinite(b.fuel_tonnes)
      && Number.isFinite(o.fuel_tonnes) && Number.isFinite(o.co2_tonnes)) {
    const fuel = b.fuel_tonnes - o.fuel_tonnes;
    return { fuel, co2: b.co2_tonnes - o.co2_tonnes,
             pct: b.fuel_tonnes > 1e-9 ? 100 * fuel / b.fuel_tonnes : 0 };
  }
  return null;
}

/* -------------------------------------------------------------- what if
   The counterfactual, one change at a time: another hull, or the same
   passage leaving up to three days earlier or later. It is planned by the
   same endpoint and request as the passage on screen, compared corridor for
   corridor with the plan as it was made at departure, and never replaces
   anything on screen. */
const WI_SHIFTS = [-3, -2, -1, 0, 1, 2, 3];

function shiftDate(iso, days) {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

function wiBase() {
  const o = S.selected;
  if (!o) return null;
  const profile = o.rerouted ? 'SAFETY_FIRST' : o.profile;
  return (S._payload?.options || []).find((p) => p.profile === profile) || null;
}

function renderWhatIf() {
  const pane = document.getElementById('whatifPane');
  if (!pane) return;
  const base = wiBase();
  const ready = !!(S.live && base && base.profile !== 'ADVISORY' && S.origin && S.destination);
  pane.hidden = !ready;
  if (!ready) return;
  const vs = document.getElementById('wiVessel');
  const current = S._payload?.request?.ship_id || S.vessel?.ship_id;
  vs.innerHTML = (S.vessels || []).map((v) => `<option value="${v.ship_id}"`
    + `${v.ship_id === current ? ' selected' : ''}>${v.name} (${v.ice_class})</option>`).join('');
  const inp = document.getElementById('depDate');
  const day = S._payload?.request?.departure_date || S.depDate;
  const sh = document.getElementById('wiShift');
  sh.innerHTML = WI_SHIFTS.map((k) => {
    const d = shiftDate(day, k);
    const off = (inp.min && d < inp.min) || (inp.max && d > inp.max);
    const label = k === 0 ? `same day (${fmtDate(d)})`
      : `${k > 0 ? '+' : '-'}${Math.abs(k)} day${Math.abs(k) > 1 ? 's' : ''} (${fmtDate(d)})`;
    return `<option value="${k}"${k === 0 ? ' selected' : ''}${off ? ' disabled' : ''}>${label}</option>`;
  }).join('');
  document.getElementById('wiOut').innerHTML = '';
}

function wiRows(a, b) {
  const pc = (o) => polarCode(o)?.rio_min;
  const back = (o) => {
    const e = o?.escape;
    if (!e) return null;
    return e.cut_off ? Infinity : (e.longest_hours ?? 0);
  };
  const chance = (o) => {
    const w = o?.ice_risk?.worst;
    return o?.ice_risk?.available ? (w && w.how === 'forecast' ? w.p : 0) : null;
  };
  const frag = (o) => (o?.stress ? o.stress.fragility : null);
  const hrs = (v) => (v === Infinity ? 'cut off' : fmtDur(v));
  return [
    ['Passage', (o) => o.duration_hours, (v) => fmtDur(v), (d) => `${d >= 0 ? '+' : '-'}${fmtDur(d)}`],
    ['Distance', (o) => o.distance_km, (v) => `${fmt(v, 0)} km`, (d) => `${signedFig(d, 0)} km`],
    ['Fuel', (o) => o.fuel_tonnes, (v) => `${fmt(v, 1)} t`, (d) => `${signedFig(d, 1)} t`],
    ['CO\u2082', (o) => o.co2_tonnes, (v) => `${fmt(v, 1)} t`, (d) => `${signedFig(d, 1)} t`],
    ['Peak ice', (o) => o.max_sic, (v) => `${Math.round(v * 100)}%`, (d) => `${signedFig(d * 100, 0)} pts`],
    ['Risk', (o) => o.risk_score, (v) => fmt(v, 0), (d) => signedFig(d, 0)],
    ['Polar Code RIO', pc, (v) => signedRio(v), (d) => signedFig(d, 1)],
    ['Way back', back, hrs, null],
    ['Ice above limit', chance, (v) => pct(v), (d) => `${signedFig(d * 100, 0)} pts`],
    ['Stress test', frag, (v) => pct(v), (d) => `${signedFig(d * 100, 0)} pts`],
  ].map(([label, get, show, delta]) => {
    const x = get(a), y = get(b);
    const ok = (v) => v !== null && v !== undefined && !Number.isNaN(v);
    const change = ok(x) && ok(y) && delta && Number.isFinite(x) && Number.isFinite(y)
      ? delta(y - x) : '';
    return `<tr><th>${label}</th><td>${ok(x) ? show(x) : '-'}</td>`
      + `<td>${ok(y) ? show(y) : '-'}</td><td>${change}</td></tr>`;
  }).join('');
}

async function runWhatIf() {
  const base = wiBase();
  const out = document.getElementById('wiOut');
  if (!base || !out) return;
  const ship = document.getElementById('wiVessel').value;
  const shift = +document.getElementById('wiShift').value;
  const req = S._payload?.request || {};
  const day = shiftDate(req.departure_date || S.depDate, shift);
  if (ship === req.ship_id && shift === 0) {
    out.innerHTML = '<span class="wi__note">Change the hull or the departure day to compare.</span>';
    return;
  }
  const btn = document.getElementById('wiRun');
  btn.disabled = true;
  out.innerHTML = '<span class="wi__note"><span class="spin"></span> Planning the what-if</span>';
  const res = await call('/routes/optimize', { method: 'POST', body: {
    ...req, ship_id: ship, departure_date: day, include_segments: false } });
  btn.disabled = false;
  const who = (S.vessels || []).find((v) => v.ship_id === ship);
  const name = `${who?.name || ship}, ${fmtDate(day)}`;
  if (!res.ok) {
    out.innerHTML = `<span class="wi__note"><b>No route for ${name}.</b> `
      + `${res.error?.message || res.error?.detail?.message || ''}</span>`;
    return;
  }
  const opts = res.data.options || [];
  const alt = opts.find((o) => o.profile === base.profile) || null;
  if (!alt || alt.profile === 'ADVISORY') {
    out.innerHTML = `<span class="wi__note"><b>No legal corridor for ${name}.</b> The `
      + `closest the router came is not sailable by that hull on that day.</span>`;
    return;
  }
  out.innerHTML = `<table class="wi__t"><thead><tr><th></th><th>As planned</th>`
    + `<th>What if</th><th>Change</th></tr></thead><tbody>${wiRows(base, alt)}</tbody></table>`
    + `<span class="wi__note">${PROFILE_LABEL[base.profile] || base.profile} corridor. What if: `
    + `${name}.</span>`;
}

/* ------------------------------------------------------ the safest route
   A diversion the navigator approves is planned under the safest-route
   criteria, from the vessel's position, clear of the hazard and its safety
   zone. It is therefore the passage's safest route, and it is shown as
   exactly that: one option, "Safest (Rerouted)", in the place of the Safest
   corridor planned at departure. There is never a "Safest" and a
   "Rerouted" side by side describing the same decision, and until a
   diversion is approved the planned options are left exactly as they were. */
const SAFEST_REROUTED = 'Safest (Rerouted)';

/** The name an option goes by, everywhere it is named. */
function routeLabel(o) {
  if (o.profile === 'ADVISORY') return 'Advisory only';
  if (o.rerouted) return SAFEST_REROUTED;
  return PROFILE_LABEL[o.profile] || o.profile;
}

/** When a rerouted route was computed, in words: "2 d 10 h into the
    passage", or "before departure" for a diversion taken at the quay. */
function reroutedWhen(o) {
  return (o.reroutedAt || 0) > 0.01
    ? `${fmtDur(o.reroutedAt)} into the passage` : 'before departure';
}

/** Make an approved diversion the passage's safest route, in its place.

    The Safest corridor from departure is replaced rather than listed
    beside it: it is no longer the safest way on from where the ship is. A
    later diversion replaces this one the same way, so there is only ever
    one safest route. Nothing calls this except an approved diversion. */
function installReroutedSafest(route) {
  const at = S.options.findIndex((o) => o.profile === 'SAFETY_FIRST');
  S.options = at >= 0
    ? S.options.map((o, i) => (i === at ? route : o))
    : [route, ...S.options];
  S.selected = route;
}

const AVOID_COLOUR = () => cssVar('--route-avoid', '#0b5cad');

/* ----------------------------------------------------------- generations
   Every async result must be about the passage that is on screen when it
   lands, not the one that was on screen when it was asked for.

   Without this, a navigator who planned Hobart to Davis, changed their mind
   and planned Cape Town to Bharati got the Cape Town corridors in the list
   and the Hobart passage in the summary, the clock and the hull: whichever
   request finished last wrote what it had, and the two halves of the screen
   described different voyages. The background corridor prefetch had the
   same flaw more dangerously - a Divert button could offer a route computed
   for a passage that no longer existed.

   `S.gen` moves whenever the passage or the selected corridor changes. Each
   async step captures it before awaiting and throws its result away if it
   has moved on. */
function nextGen() { S.gen = (S.gen || 0) + 1; return S.gen; }
const stale = (g) => g !== S.gen;

/* ================================================================ voyage
   The backend voyage engine is the authority on the passage once a corridor
   is chosen: it monitors the route ahead against the forecast at the times
   the ship will get there, proposes replacements from the ship's CURRENT
   position, and changes the active route only when the navigator approves.
   The console's job is to play that voyage back and put its decisions in
   front of the navigator, using the alert, radar view, Divert and Continue
   it already has.

   The engine runs ahead of the animation from the moment the voyage is
   created, a day per request, until it arrives or needs a decision, so its
   checks are done before the hull gets there rather than while it waits.
   The animation may never run past the last point the engine has checked,
   so the hull never sails over water nobody has assessed; if a decision is
   pending it stops exactly where the engine stopped, and nothing the engine
   found further ahead is shown before the hull reaches it (`voyageView`).
   Without an engine (API offline, or the voyage could not be created) the
   older conflict-based alert remains. */
const VOYAGE_CHUNK_H = 24;
const VOYAGE_OBJECTIVES = new Set(['SAFETY_FIRST', 'BALANCED', 'SPEED_FIRST']);

function voyageLive() { return !!(S.live && S.voyage); }

/** The furthest hour the animation may show: what the engine has checked. */
function voyageCap() {
  const v = S.voyage;
  if (!v || v.state === 'ARRIVED') return Infinity;
  return v.clock_hours;
}

function voyageHalted() {
  const v = S.voyage;
  return !!v && (v.paused_for_decision || v.state === 'NO_SAFE_ROUTE');
}

/** Start monitoring the selected corridor. `atHours` catches a voyage up to
    a clock that is already running. */
async function startVoyage(atHours = 0) {
  S.voyage = null;
  S.voyageBusy = false;
  S.voyagePending = false;
  if (!S.live || !S.selected?.segments?.length) return false;
  const g = S.gen;
  // Until the engine has assessed the route, the hull waits where it is.
  // Play still works; the chart tag says why it is holding. Without this the
  // hull ran ahead on the older check and snapped back to the start when the
  // voyage arrived.
  S.voyagePending = true;
  S.voyagePendingAt = Math.max(0, atHours);
  renderFieldTags();
  renderGate();                           // hides the older local alert meanwhile
  // An advisory route breaks the hull's limit by construction; the engine
  // refuses to sail it and the older advisory alert stays in charge.
  const objective = VOYAGE_OBJECTIVES.has(S.selected.profile)
    ? S.selected.profile : (S.selected.objective || 'SAFETY_FIRST');
  const res = await call('/voyages', { method: 'POST', body: {
    origin: S.origin, destination: S.destination,
    ship_id: S.vessel.ship_id, departure_date: S.depDate, objective,
    segments: S.selected.segments, forecast_policy: 'daily_reissue',
    start_hours: Math.max(0, atHours),
  } });
  if (stale(g)) return false;
  S.voyagePending = false;
  renderFieldTags();
  if (!res.ok) { S.voyage = null; renderGate(); return false; }
  S.voyage = res.data;
  renderGate();
  renderFieldTags();
  pumpVoyage();
  return true;
}

/** Run the engine on ahead of the animation, to arrival or a decision. */
async function pumpVoyage() {
  const v = S.voyage;
  if (!voyageLive() || S.voyageBusy === v.voyage_id) return;
  if (v.state === 'ARRIVED' || voyageHalted()) return;
  const g = S.gen;
  const id = v.voyage_id;
  S.voyageBusy = id;              // this voyage's request, and no other's
  const res = await call(`/voyages/${id}/advance`, { method: 'POST',
    body: { to_hours: v.clock_hours + VOYAGE_CHUNK_H } });
  if (S.voyageBusy === id) S.voyageBusy = false;
  if (stale(g) || !res.ok || S.voyage?.voyage_id !== id) return;
  S.voyage = res.data;
  renderGate();
  renderFieldTags();
  if (!voyageHalted()) pumpVoyage();
}

/** What the navigator should be seeing at hour `h` of the passage.

    The engine may already have looked further ahead than the animation has
    reached; nothing it found beyond `h` is shown until the ship gets there. */
function voyageView(h) {
  const v = S.voyage;
  if (!v) return { level: 'clear' };
  const atHalt = voyageHalted() && h >= v.clock_hours - 0.01;
  if (atHalt) {
    const p = v.pending_proposal;
    if (v.state === 'NO_SAFE_ROUTE') {
      const e = [...v.events].reverse().find((x) => x.type === 'NO_SAFE_ROUTE');
      return { level: 'danger', kind: 'NO_SAFE_ROUTE', event: e };
    }
    return { level: p && p.route_invalid_when_proposed ? 'danger' : 'warning',
             kind: 'PROPOSAL', proposal: p };
  }
  // Hazards announced up to now that are still ahead of the hull, on the
  // route that was active at `h`. A finding made against a route since
  // replaced says nothing about the new one, and a later announcement of the
  // same hazard supersedes an earlier one.
  let ver = 1;
  for (const e of v.events) {
    if (e.sim_hours > h + 1e-6) break;
    ver = e.route_version;
  }
  const latest = new Map();
  for (const e of v.events) {
    if (e.sim_hours > h + 1e-6) break;
    if (e.type !== 'HAZARD_PROJECTED' && e.type !== 'HAZARD_ESCALATED') continue;
    if (e.route_version !== ver || !e.details.hazard) continue;
    latest.set(`${e.details.hazard.kind}|${e.details.hazard.ref}`, e.details.hazard);
  }
  let worst = null;
  const rank = { clear: 0, watch: 1, replan: 2, invalid: 3 };
  for (const f of latest.values()) {
    if (f.at_hours < h) continue;
    if (!worst || rank[f.level] > rank[worst.level]
        || (rank[f.level] === rank[worst.level] && f.at_hours < worst.at_hours)) {
      worst = f;
    }
  }
  // The state the engine was in at `h`.
  let state = 'NORMAL';
  for (const e of v.events) {
    if (e.sim_hours > h + 1e-6) break;
    if (e.type === 'ROUTE_MONITOR_WATCH' || e.type === 'CURRENT_ROUTE_RETAINED'
        || e.type === 'REPLAN_NO_ALTERNATIVE') state = 'WATCH';
    else if (e.type === 'ROUTE_MONITOR_CLEAR') state = 'NORMAL';
    else if (e.type === 'REPLAN_RECOMMENDED') state = 'REPLAN_RECOMMENDED';
    else if (e.type === 'VOYAGE_RESUMED') state = e.details.state || 'NORMAL';
    else if (e.type === 'VOYAGE_ARRIVED') state = 'ARRIVED';
  }
  if (state === 'NORMAL' || state === 'ARRIVED' || !worst) return { level: 'clear' };
  return { level: 'caution', kind: state, finding: worst };
}

/* A bridge team's terms for a closing contact, spelled out on hover. */
const CPA = '<abbr title="Closest point of approach: the least distance between '
  + 'the track and the berg, on its forecast drift">CPA</abbr>';
const TCPA = '<abbr title="Time to the closest point of approach, from now">TCPA</abbr>';

function _findingHead(f) {
  if (!f) return 'Hazard ahead on the current route';
  if (f.kind === 'ICEBERG') return `Iceberg ${f.ref} ahead on the current route`;
  if (f.kind === 'ICE') return 'Forecast ice closes on the route ahead';
  if (f.kind === 'CLOSURE') return 'Pack closing on the route ahead';
  if (f.kind === 'ESCAPE') {
    return f.ref === 'corridor-lost' ? 'Escape corridor lost on the route ahead'
      : 'A long way back to open water on the route ahead';
  }
  if (f.kind === 'STRESS') return `Stress test: ${f.ref} meets the route ahead`;
  return 'Hazard ahead on the current route';
}

function _findingLine(f) {
  if (!f) return '';
  const eta = fmtDur(Math.max(f.at_hours - S.clock, 0));
  const m = f.metrics || {};
  if (f.kind === 'ICEBERG') {
    return `<strong>${f.ref}</strong>${m.length_km ? ` (${fmt(m.length_km, 0)} km across)` : ''}: `
      + `${CPA} <strong>${fmt(m.cpa_km, 0)} km</strong>, ${TCPA} <strong>${eta}</strong>, against a `
      + `${fmt(m.safety_radius_km, 0)} km keep-out made of its size, its 90% `
      + `uncertainty (${fmt(m.r90_km, 0)} km) and the standoff.`;
  }
  return `In <strong>${eta}</strong>: ${f.reason}`;
}

/* ------------------------------------------------------------- dismiss
   Every live alert carries a Dismiss control. Dismissing hides THAT alert
   (identified by what it is about) until the route changes; it never changes
   the route and never decides anything. If the passage is held for a
   decision, it stays held: pressing play brings the alert back. */
function gateDismissed(key) {
  S._gateKey = key;
  return !!S.dismissedAlerts && S.dismissedAlerts.has(key);
}
function hideGate(host) {
  host.hidden = true;
  host.innerHTML = '';
}
const DISMISS_BTN = '<button class="gate__x" id="gateDismiss" type="button" '
  + 'aria-label="Dismiss alert" title="Dismiss">&times;</button>';
function wireDismiss() {
  const x = document.getElementById('gateDismiss');
  if (!x) return;
  x.addEventListener('click', () => {
    if (!S.dismissedAlerts) S.dismissedAlerts = new Set();
    if (S._gateKey) S.dismissedAlerts.add(S._gateKey);
    const host = document.getElementById('gate');
    if (host) hideGate(host);
    renderFieldTags();
  });
}
/** A held passage whose alert was dismissed: play shows it again. */
function undismissCurrentGate() {
  if (S.dismissedAlerts && S._gateKey) S.dismissedAlerts.delete(S._gateKey);
}

/** The alert, from voyage state, in the gate the console already has. */
function renderVoyageGate() {
  const host = document.getElementById('gate');
  if (!host) return;
  const view = voyageView(S.clock);
  if (view.level === 'clear' || !S.selected) {
    host.hidden = true;
    host.innerHTML = '';
    return;
  }
  const tone = severityColour(view.level === 'danger' ? 'critical'
    : view.level === 'warning' ? 'warning' : 'caution');
  let label = 'WATCH', head = '', body = '', actions = '', second = '';

  if (view.kind === 'NO_SAFE_ROUTE') {
    label = 'NO SAFE ROUTE';
    head = 'No safe route under current conditions';
    body = view.event?.details?.reason || 'The route ahead breaks a hard safety '
      + 'constraint and no alternative satisfies them.';
    second = '<span class="gate__locked">The vessel should not proceed on '
      + 'this route.</span>';
  } else if (view.kind === 'PROPOSAL' && view.proposal) {
    const p = view.proposal;
    const trig = p.trigger?.[0];
    const invalid = p.route_invalid_when_proposed;
    label = invalid ? 'DANGER' : 'HAZARD';
    head = _findingHead(trig);
    body = _findingLine(trig)
      + (invalid ? ' This breaks a hard safety limit on the current route.'
                 : ' The current route remains valid; the clock is held until you decide.');
    const d = p.deltas || {};
    const free = Math.abs(d.distance_km || 0) < 1 && Math.abs(d.fuel_tonnes || 0) < 0.05;
    actions = `<button class="gate__go" id="gateDivert" type="button">Divert`
      + `<em>${free ? 'no extra distance or fuel'
        : costLine(d.distance_km, d.fuel_tonnes, d.co2_tonnes, d.eta_hours)}</em></button>`;
    second = invalid || S.voyage.proposal_declined_route_invalid
      ? `<span class="gate__locked">The current route cannot be continued.</span>`
      : `<button class="gate__alt" id="gateAccept" type="button">Continue current route</button>`;
  } else {
    const f = view.finding;
    label = view.kind === 'REPLAN_RECOMMENDED' ? 'CLOSING' : 'WATCH';
    head = _findingHead(f).replace('ahead on the current route', 'being watched');
    body = _findingLine(f) + (view.kind === 'REPLAN_RECOMMENDED'
      ? ' A replacement will be proposed once the post-decision cooldown has run.'
      : ' Legal, and being monitored; no decision is needed yet.');
  }

  const key = ['voyage', S.voyage.voyage_id, S.voyage.active_route?.version,
    view.kind, view.proposal?.proposal_id || '',
    view.finding ? `${view.finding.kind}:${view.finding.ref}:${view.finding.level}` : '',
  ].join('|');
  if (gateDismissed(key)) { hideGate(host); return; }

  host.hidden = false;
  host.style.setProperty('--gate-tone', tone);
  host.innerHTML = `<div class="gate__k" style="color:${tone}">${label}</div>`
    + `<div class="gate__main"><b>${head}</b><p>${body}</p>`
    + `<div class="gate__acts">${actions}${second}</div></div>${DISMISS_BTN}`;
  const go = document.getElementById('gateDivert');
  if (go) go.addEventListener('click', () => voyageDecide(true));
  const acc = document.getElementById('gateAccept');
  if (acc) acc.addEventListener('click', () => voyageDecide(false));
  wireDismiss();
}

/** Focus the chart on the vessel when a decision is needed. */
function focusOnVessel() {
  if (S.view !== 'radar' && S.selected) {
    S._viewBeforeAlert = S.view;
    setView('radar');
  }
}
function restoreView() {
  if (S._viewBeforeAlert) {
    setView(S._viewBeforeAlert);
    S._viewBeforeAlert = null;
  }
}

let _lastVoyageView = '';
function voyageMonitor() {
  pumpVoyage();
  const cap = voyageCap();
  if (S.clock > cap) S.clock = cap;       // never past what has been checked
  // Caught up with the engine: the hull waits for the next check to land.
  const waiting = S.playing && !voyageHalted() && S.clock >= cap - 0.01;
  if (waiting !== !!S.voyageWaiting) { S.voyageWaiting = waiting; renderFieldTags(); }
  const view = voyageView(S.clock);
  const sig = `${view.level}|${view.kind || ''}|${view.proposal?.proposal_id || ''}`
    + `|${view.finding?.ref || ''}`;
  if (sig !== _lastVoyageView) {
    _lastVoyageView = sig;
    renderVoyageGate();
    renderFieldTags();
  }
  if (voyageHalted() && S.clock >= cap - 0.01) {
    S._resumeAfterDecision = S._resumeAfterDecision || S.playing;
    stopPlay();
    setClockEnabled(false);
    focusOnVessel();
    return true;
  }
  return false;
}

/** The navigator's decision, sent to the engine. The only way the route changes. */
async function voyageDecide(approve) {
  const v = S.voyage;
  const p = v?.pending_proposal;
  if (!p || S.deciding === p.proposal_id) return;   // already on its way
  const oldVersion = v.active_route.version;
  const g = S.gen;
  S.deciding = p.proposal_id;
  const res = await call(`/voyages/${v.voyage_id}/decision`, { method: 'POST',
    body: { proposal_id: p.proposal_id, approve } });
  S.deciding = null;
  // The passage was replaced while the decision was in flight.
  if (stale(g) || S.voyage?.voyage_id !== v.voyage_id) return;
  if (!res.ok) {
    toast('Decision not recorded', res.error?.message || 'The engine refused it.');
    return;
  }
  S.voyage = res.data;
  if (approve && S.voyage.active_route.version !== oldVersion) {
    adoptVoyageRoute();
  } else if (!approve) {
    toast('Current route retained',
      S.voyage.state === 'ROUTE_INVALID'
        ? 'It breaks a hard limit ahead, so the passage stays held.'
        : 'Your decision is recorded. Monitoring continues.');
  }
  _lastVoyageView = '';
  restoreView();
  renderGate();
  renderFieldTags();
  const blocked = voyageHalted() && S.clock >= voyageCap() - 0.01;
  setClockEnabled(S.totalHours > 0 && !blocked);
  draw();
  if (!blocked && S._resumeAfterDecision) startPlay();
  S._resumeAfterDecision = false;
  pumpVoyage();
}

/** Take the engine's new active route as the passage being flown.

    It is the whole voyage from departure: the part already sailed,
    unchanged, then the replacement from where the ship is. The clock does
    not move, so neither does the ship. It becomes the passage's safest
    route, and every figure on it - distance, time, fuel, ice, risk - is the
    engine's own for that whole route, never carried over from the route it
    replaced. */
function adoptVoyageRoute() {
  const v = S.voyage;
  const active = v.active_route;
  const segs = active.segments;
  const t = active.totals;
  const sc = active.score || {};
  const upd = [...v.events].reverse().find((e) => e.type === 'ROUTE_UPDATED');
  S.supersededRoute = S.selected
    ? { waypoints: truePath(S.selected), profile: S.selected.profile } : null;
  const last = segs[segs.length - 1];
  installReroutedSafest({
    route_id: null, profile: 'SAFETY_FIRST', rerouted: true,
    objective: v.objective, version: active.version,
    reroutedAt: upd?.details?.replaced_from_hours ?? v.clock_hours,
    segments: segs,
    waypoints: segs.map((s) => [s.from_lon, s.from_lat]).concat([[last.to_lon, last.to_lat]]),
    distance_km: t.distance_km, duration_hours: t.duration_hours,
    fuel_tonnes: t.fuel_tonnes, co2_tonnes: t.co2_tonnes,
    max_sic: sc.max_sic ?? t.max_sic,
    mean_sic: sc.mean_sic, heavy_ice_km: sc.heavy_ice_km,
    closest_iceberg_km: sc.closest_iceberg_km, mean_speed_kn: sc.mean_speed_kn,
    risk_score: sc.risk_score, risk_band: sc.risk_band, saving: {},
    // The engine's IMO POLARIS and route checks for the route ahead, now.
    polar_code: active.polar_code || null,
    escape: active.escape || null,
    ice_risk: active.ice_risk || null,
    stress: active.stress || null,
  });
  S._clock = routeClock();
  S.totalHours = S._clock?.total || 0;
  S.conflicts = [];
  const d = upd?.details || {};
  toast(`Now on ${SAFEST_REROUTED}`,
    `${costLine(d.distance_delta_km, d.fuel_delta_tonnes, d.co2_delta_tonnes,
      d.eta_delta_hours || 0)}. Carrying on.`);
  renderOptions(S._payload || {});
  renderSummary();
  renderWhatIf();
  loadConflicts().then(() => { renderFieldTags(); draw(); });
}


/* --------------------------------------------------------------- the gate
   How bad is the worst thing on this track, and what is the console allowed
   to let you do about it?

   The ladder rises with the iceberg's own probability statement, not with a
   distance someone picked. `caution` means the track clears the 90% credible
   radius but not by much; `warning` means it passes inside it, so nine
   tenths of that berg's probable positions are further from its forecast
   point than your hull is; `danger` means it passes inside the 50% radius,
   where more likely than not the berg is between you and where you think it
   is.

   A warning can be overridden. A master is entitled to accept risk, and a
   console that will not let them is a console they will stop using. But the
   acceptance is deliberate and it is logged, and until it is given the
   passage clock does not run.

   Danger cannot be overridden. At that point the useful answer is the other
   route, and a big tabular berg is not only an impact risk: it plugs the
   pack and compacts ice against itself, which is how a ship ends up beset
   rather than merely close. */
const GATE = { clear: 0, caution: 1, warning: 2, danger: 3 };
const LEVEL_OF = { critical: 'danger', warning: 'warning', caution: 'caution' };

/** Conflicts worth a navigator's attention. The rest are not shown at all.

    A berg that clears its safety zone comfortably is real, and it stays on
    the chart as a shape, but it does not belong in a list of things to
    decide about. A panel that reports six conflicts when all six are
    harmless trains people to close the panel. */
function actionable(conflicts) {
  return (conflicts || []).filter((c) => c.severity !== 'info');
}

/** Conflicts still AHEAD of the hull and not already decided about.

    This is what makes the check monitoring rather than a one-off report. A
    berg astern is not a decision any more, and a berg the master has already
    said to continue past is not a new question. Everything else in front of
    the ship is live, and is re-evaluated every time the passage clock moves
    or the forecast is re-checked. */
function liveHazards(conflicts) {
  const acked = new Set(S.acked);
  const diverted = new Set(S.diverted);
  return actionable(conflicts).filter((c) => {
    if (acked.has(c.iceberg_id)) return false;
    // Already routed clear of this one: only a genuine re-entry into its
    // safety zone is news, not the wide caution band outside it.
    if (diverted.has(c.iceberg_id) && c.severity === 'caution') return false;
    // A small lookback so a hazard does not vanish the instant the hull
    // draws level with it; the decision stays up while it is abeam.
    return c.tcpa_hours >= S.clock - 1;
  });
}

function gateLevel(conflicts) {
  let worst = 'clear';
  for (const c of liveHazards(conflicts)) {
    const lvl = LEVEL_OF[c.severity] || 'clear';
    if (GATE[lvl] > GATE[worst]) worst = lvl;
  }
  return worst;
}

/** The bergs the gate is about: those inside their safety zone.

    The zone is the berg's own half-length, plus the 90% credible radius of
    its forecast position, plus the standoff the operator configured. All
    three are needed: the first is the ice, the second is where the ice
    probably is, and the third is how much water the bridge wants. */
function breachingIds(conflicts) {
  return liveHazards(conflicts)
    .filter((c) => c.severity === 'critical' || c.severity === 'warning')
    .map((c) => c.iceberg_id);
}

/** Bergs worth pre-computing a diversion around, before they become danger. */
function watchIds(conflicts) {
  const ids = breachingIds(conflicts);
  if (ids.length) return ids;
  return liveHazards(conflicts).filter((c) => c.severity === 'caution')
    .map((c) => c.iceberg_id);
}

/** Is the passage clock allowed to run? */
function passageBlocked() {
  if (S.voyagePending) return false;      // holding, not blocked: see monitor()
  if (voyageLive()) return voyageHalted() && S.clock >= voyageCap() - 0.01;
  const lvl = gateLevel(S.conflicts);
  if (lvl === 'danger') return true;
  if (lvl === 'warning') return !S.override;
  return false;
}

let map = null;
let landMask = null;
let landStride = 4;
let rafId = null;
let lastFrame = 0;

/* ------------------------------------------------------------ API + log */
function logCall(method, path, ms, status, ok) {
  const host = document.getElementById('apiLog');
  if (!host) return;
  const row = el('div', { class: 'api-row' });
  row.innerHTML = `<span class="api-row__m">${method}</span>`
    + `<span class="api-row__p" title="${path}">${path}</span>`
    + `<span class="api-row__s${ok ? '' : ' bad'}">${status} · ${Math.round(ms)}ms</span>`;
  host.prepend(row);
  while (host.children.length > 50) host.lastChild.remove();
}

async function call(path, opts = {}) {
  const t0 = performance.now();
  const res = await api(path, opts);
  logCall(opts.method || 'GET', path, performance.now() - t0,
    res.ok ? 200 : (res.status || 'ERR'), res.ok);
  return res;
}

function busy(on, msg) {
  const b = document.getElementById('busy');
  const m = document.getElementById('busyMsg');
  if (m && msg) m.textContent = msg;
  if (b) b.hidden = !on;
}

/* ------------------------------------------------------------ bootstrap */
async function main() {
  map = new PolarMap(document.getElementById('chart'),
    { bounds: ANTARCTIC_BOUNDS, padding: 10 });

  const health = await call('/health');
  S.live = !!health.ok;
  S.health = health.ok ? health.data : null;
  try { S.snapshot = await loadSnapshot(); } catch { S.snapshot = null; }
  if (S.snapshot?.hemisphere?.land_mask) {
    landMask = S.snapshot.hemisphere.land_mask;
    landStride = S.snapshot.hemisphere.stride || 4;
  }

  renderDiagnostics(health.ok ? health.data : null);
  initDate();
  buildLayers();
  syncHazardLegend();
  await loadPlaces();
  await loadVessels();
  await loadField(0);

  wireEvents();
  _ready();
  initThemeToggle();
  onThemeChange(() => {
    _rgbCache.clear(); paintLegends(); renderChartLegend();
    if (S.conflicts.length) renderConflicts(null);
    if (S.options.length) {
      renderOptions(S._payload || {});
      renderSummary();
      renderAdvisories(S._payload?.advisories || []);
    }
    draw();
  });
  paintLegends();
  renderChartLegend();
  draw();
}

function initDate() {
  const inp = document.getElementById('depDate');
  // A near-real-time store (scripts.ingest_nrt) is served in place of the
  // archive: plan from the latest day it covers, which is where its
  // forecast is issued from.
  const nrt = S.health?.store?.nrt;
  const store = nrt ? S.health.store : S.snapshot?.store;
  if (store?.start) inp.min = store.start;
  if (store?.end) {
    const end = new Date(store.end);
    if (!nrt) end.setDate(end.getDate() - 8);
    inp.max = end.toISOString().slice(0, 10);
  }
  S.depDate = nrt ? nrt.forecast_from : DEFAULT_DEPARTURE;
  inp.value = S.depDate;
}

/* ------------------------------------------------------------- places */
async function loadPlaces() {
  const res = await call('/places?routable_only=true');
  S.places = res.ok ? (res.data.places || []) : [];
  const from = document.getElementById('fromSel');
  const to = document.getElementById('toSel');
  if (!S.places.length) {
    from.innerHTML = to.innerHTML = '<option value="">API offline</option>';
    return;
  }

  const groups = { port: 'Gateway ports', station: 'Antarctic stations' };
  const opts = (sel) => Object.entries(groups).map(([kind, label]) => {
    const rows = S.places.filter((p) => p.kind === kind);
    if (!rows.length) return '';
    return `<optgroup label="${label}">` + rows.map((p) =>
      `<option value="${p.place_id}">${p.name}, ${p.country}</option>`
    ).join('') + '</optgroup>';
  }).join('');

  from.innerHTML = `<option value="">Choose a departure point</option>${opts()}`;
  to.innerHTML = `<option value="">Choose a destination</option>${opts()}`;

  // Open on the NCPOR case: Cape Town is the real staging port for the
  // Indian programme, Bharati the destination.
  from.value = 'PORT-CPT';
  to.value = 'STN-BHA';
  selectPlace('from', 'PORT-CPT');
  selectPlace('to', 'STN-BHA');
}

function placeById(id) { return S.places.find((p) => p.place_id === id) || null; }

function selectPlace(which, id) {
  const p = placeById(id);
  const note = document.getElementById(which === 'from' ? 'fromNote' : 'toNote');
  if (!p) {
    if (which === 'from') { S.from = null; S.origin = null; }
    else { S.to = null; S.destination = null; }
    if (note) note.textContent = '';
    paintWaypoints(); invalidate(); refreshPlan();
    return;
  }
  const a = p.approach;
  const pt = { lon: a.lon, lat: a.lat };
  if (which === 'from') { S.from = p; S.origin = pt; }
  else { S.to = p; S.destination = pt; }

  if (note) {
    // Only the inland case is stated: there no ship reaches the station.
    note.innerHTML = a.entry_kind === 'inland_resupply'
      ? `<b>${p.name} is inland.</b> The route ends at the ice-shelf edge, `
        + `<b>${fmt(a.approach_km, 0)} km</b> from the station, where ships `
        + `discharge. Cargo goes overland; no ship sails to the station.`
      : '';
  }
  paintWaypoints(); invalidate(); refreshPlan();
}

/* -------------------------------------------------------------- vessels */
async function loadVessels() {
  const sel = document.getElementById('vesselSel');
  let list = [];
  if (S.live) {
    const res = await call('/ships');
    if (res.ok) list = res.data;
  }
  if (!list.length) list = S.snapshot?.vessels || [];
  S.vessels = list;
  sel.innerHTML = list.map((v) =>
    `<option value="${v.ship_id}">${v.name}${v.is_demo ? '' : '  (yours)'}</option>`
  ).join('');
  const pref = list.find((v) => v.ship_id === 'POLARIS-DEMO-1') || list[0];
  if (pref) { sel.value = pref.ship_id; selectVessel(pref.ship_id); }
}

function selectVessel(shipId) {
  S.vessel = S.vessels.find((v) => v.ship_id === shipId) || null;
  const card = document.getElementById('vesselCard');
  const del = document.getElementById('delVessel');
  const v = S.vessel;
  if (!card || !v) { if (card) card.innerHTML = ''; return; }
  card.innerHTML =
    `<div class="row"><span>Ice class</span>`
    + `<span class="class-chip">${v.ice_class}</span></div>`
    + `<div class="row"><span>Concentration limit</span>`
    + `<b>${v.max_sic != null ? Math.round(v.max_sic * 100) + '%' : '-'}</b></div>`
    + `<div class="row"><span>Service speed</span><b>${fmt(v.service_speed_kn, 1)} kn</b></div>`
    + `<div class="row"><span>Length / draft</span>`
    + `<b>${fmt(v.length_m, 0)} / ${fmt(v.draft_m, 1)} m</b></div>`;
  // The provenance prose for each demo hull is real and worth keeping, but
  // it is reference material, not something a navigator reads while planning.
  // It lives in the diagnostics drawer and the API docs instead.
  if (del) del.hidden = !!v.is_demo || !S.live;
  invalidate();
}

async function submitVessel(ev) {
  ev.preventDefault();
  const form = ev.currentTarget;
  const err = document.getElementById('addErr');
  err.hidden = true;
  if (!S.live) {
    err.textContent = 'Registering a vessel needs the API. Start it with: '
      + 'python -m scripts.serve';
    err.hidden = false; return;
  }
  const fd = new FormData(form);
  busy(true, 'Registering vessel');
  const res = await call('/ships', { method: 'POST', body: {
    name: String(fd.get('name') || '').trim(),
    ice_class: fd.get('ice_class'),
    length_m: +fd.get('length_m'), draft_m: +fd.get('draft_m'),
    service_speed_kn: +fd.get('service_speed_kn'),
    base_fuel_tph: +fd.get('base_fuel_tph'),
  } });
  busy(false);
  if (!res.ok) {
    err.textContent = res.error?.message || 'The registry rejected those particulars.';
    err.hidden = false; return;
  }
  form.reset();
  document.getElementById('addForm').hidden = true;
  await loadVessels();
  document.getElementById('vesselSel').value = res.data.ship_id;
  selectVessel(res.data.ship_id);
}

async function removeVessel() {
  if (!S.vessel || S.vessel.is_demo || !S.live) return;
  busy(true, 'Removing vessel');
  const res = await call(`/ships/${encodeURIComponent(S.vessel.ship_id)}`,
    { method: 'DELETE' });
  busy(false);
  if (res.ok || res.status === 204) {
    document.getElementById('addForm').hidden = true;
    await loadVessels();
  }
}

/* ---------------------------------------------------------------- field */
/** Load the sea-ice field for a forecast lead. Cached by lead so scrubbing
    the clock does not refetch the same day over and over. */
const fieldCache = new Map();
// Requests in flight, by the same key. The clock asks for the field on
// every frame while it plays, and before this each frame that landed
// before the first answer sent the same request again.
const fieldFlights = new Map();

async function loadField(lead) {
  const key = `${S.depDate}|${lead}`;
  if (fieldCache.has(key)) { applyField(fieldCache.get(key), lead); return; }
  if (fieldFlights.has(key)) return fieldFlights.get(key);
  const flight = fetchField(key, lead).finally(() => fieldFlights.delete(key));
  fieldFlights.set(key, flight);
  return flight;
}

async function fetchField(key, lead) {
  let data = null;
  if (S.live) {
    const path = lead === 0
      ? `/sea-ice/current?stride=2&date=${S.depDate}`
      : `/sea-ice/forecast?lead_day=${lead}&stride=2&init_date=${S.depDate}`;
    const res = await call(path);
    if (res.ok) data = res.data;
  }
  if (!data) {
    const hemi = S.snapshot?.hemisphere;
    const f = hemi?.fields || {};
    const pick = f.september_maximum || f.june || f.december || f.february_minimum;
    if (pick) {
      data = { values: pick.values, stride: hemi.stride || 4, date: pick.date,
               lead_day: 0, extent_km2: pick.extent_km2, offline: true };
    }
  }
  if (data) fieldCache.set(key, data);
  // A field for a departure day no longer on screen is kept, not drawn.
  if (key === `${S.depDate}|${lead}`) applyField(data, lead);
}

function applyField(data, lead) {
  S.field = data;
  S.fieldLead = lead;
  const d = document.getElementById('fieldDate');
  const l = document.getElementById('fieldLead');
  if (d) d.textContent = data?.date ? fmtDate(data.date) : '-';
  if (l) {
    l.textContent = !data ? 'no field'
      : data.offline ? 'snapshot, observed'
        : lead === 0 ? 'observed, NSIDC'
          : `forecast, lead +${lead}d`;
  }
  renderFieldTags();
}

/** The one tag on the chart, and only when it means something.

    The data source and the ice-class limit used to sit here too. They are
    facts about the setup rather than things to act on, and they are already
    in the vessel card and the diagnostics drawer. Bergs that clear their
    keep-out are left out for a sharper reason: a tag reading "6 berg
    conflicts" when all six are harmless teaches a navigator to ignore the
    tag, and then it is worth less than nothing on the day it matters.

    Kept out of `applyField` so it can be refreshed when the CONFLICT picture
    changes, not only when the ice field is redrawn - conflicts arrive after
    the field does, so rendering it there alone left the tag a step behind. */
function renderFieldTags() {
  const tags = document.getElementById('fieldTags');
  if (!tags) return;
  if (S.voyagePending || (voyageLive() && S.voyageWaiting)) {
    tags.innerHTML = '<span class="tag">Assessing the route ahead</span>';
    return;
  }
  if (S._gateKey && S.dismissedAlerts?.has(S._gateKey) && passageBlocked()) {
    tags.innerHTML = '<span class="tag tag--alert">Decision pending: press play to review</span>';
    return;
  }
  const live = liveHazards(S.conflicts);
  tags.innerHTML = live.length
    ? `<span class="tag tag--alert" style="color:${severityColour(live[0].severity)}">`
      + `${live.length} berg${live.length > 1 ? 's' : ''} to watch</span>`
    : '';
}

async function loadHazard() {
  if (!S.live || !S.layers.hazard) return;
  // The field for the day the router planned on (lead 1), so what is drawn is
  // exactly what it was given; it is already computed by the route search,
  // where asking for the departure day computed a second one from scratch.
  const day = S._payload?.forecast_date || S.depDate;
  const res = await call(`/icebergs/hazard/field?date=${day}&stride=3`);
  S.hazard = res.ok ? res.data : null;
}

async function loadBergs() {
  if (!S.live) { S.bergs = []; return; }
  // `as_of` is not optional here. Without it the endpoint returns each berg's
  // LAST observed fix, wherever in the archive that falls, and the chart ends
  // up drawing hazards where they are not: against the routing positions the
  // median berg was 38 km out and the worst 386 km. With it, what is drawn is
  // exactly what the router and the conflict engine were given.
  const res = await call(`/icebergs?limit=80&as_of=${S.depDate}`);
  S.bergs = res.ok && Array.isArray(res.data) ? res.data : [];
}

/* ------------------------------------------------- passage interpolation */
/** The true routed path with the hour the hull reaches each point.

    `option.waypoints` is a simplified list for a navigator to steer by, and
    is NOT the path the engine costed: on a Cape Town run it strays up to
    47 km from it. Anything geometric has to use the segments. */
function routeClock() {
  const o = S.selected;
  if (!o?.segments?.length) return null;
  const lat = [], lon = [], hrs = [];
  let t = 0;
  o.segments.forEach((s, i) => {
    if (i === 0) { lat.push(s.from_lat); lon.push(s.from_lon); hrs.push(0); }
    t += s.hours || 0;
    lat.push(s.to_lat); lon.push(s.to_lon); hrs.push(t);
  });
  // Unwrapped once, here, so every consumer interpolates a continuous
  // series. Anything that needs a real longitude wraps the result.
  return { lat, lon: unwrapLons(lon), hrs, total: t };
}

/** The true path of an option as [[lon, lat], ...] for drawing. */
function truePath(option) {
  if (!option?.segments?.length) return option?.waypoints || [];
  const out = [[option.segments[0].from_lon, option.segments[0].from_lat]];
  for (const s of option.segments) out.push([s.to_lon, s.to_lat]);
  return out;
}

/** Split the true path at the hour the clock shows, so the sailed line ends
    exactly under the vessel rather than at a fraction of the point count. */
function pathSplitAt(hours) {
  const rc = S._clock;
  if (!rc) return { done: [], todo: [] };
  const done = [], todo = [];
  for (let i = 0; i < rc.hrs.length; i++) {
    (rc.hrs[i] <= hours ? done : todo).push([rc.lon[i], rc.lat[i]]);
  }
  const v = vesselAt(hours);
  if (v) { done.push([v.lon, v.lat]); todo.unshift([v.lon, v.lat]); }
  return { done, todo };
}

/** Screen-space heading so the hull points along its track. True bearing is
    wrong here: on a polar stereographic chart north is only screen-up on one
    meridian. */
function headingAt(hours) {
  const rc = S._clock;
  if (!rc || !map) return null;
  const a = vesselAt(Math.max(0, hours - 0.5));
  const b = vesselAt(Math.min(rc.total, hours + 0.5));
  if (!a || !b) return null;
  const [ax, ay] = map.project(a.lon, a.lat);
  const [bx, by] = map.project(b.lon, b.lat);
  const dx = bx - ax, dy = by - ay;
  if (Math.hypot(dx, dy) < 0.01) return null;
  // The marker points to -y at heading 0.
  return Math.atan2(dx, -dy);
}

function interp(xs, ys, x) {
  if (!xs.length) return null;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let i = 1;
  while (i < xs.length && xs[i] < x) i++;
  const f = (x - xs[i - 1]) / ((xs[i] - xs[i - 1]) || 1);
  return ys[i - 1] + f * (ys[i] - ys[i - 1]);
}

/** Make a longitude series continuous, so it can be interpolated at all.

    Longitude is not a number line, it is a circle cut at the antimeridian,
    and an Antarctic passage crosses that cut routinely: Scott Base to Davis
    does it twice. Interpolating 179.6 to -179.6 linearly does not travel the
    0.8 degrees between them, it travels the 359.2 the other way, and
    whatever is being positioned - the hull, a berg - swings across the globe
    and back while it traverses that one segment.

    Unwrapping adds or subtracts 360 so each step is the SHORT one. The
    series then runs continuously (possibly outside [-180, 180], which is
    fine and is the point) and linear interpolation on it is correct. Wrap
    the single interpolated result back with `wrapLon`. */
function unwrapLons(lons) {
  const out = [];
  let offset = 0;
  for (let i = 0; i < lons.length; i++) {
    if (i > 0) {
      const step = lons[i] - lons[i - 1];
      if (step > 180) offset -= 360;
      else if (step < -180) offset += 360;
    }
    out.push(lons[i] + offset);
  }
  return out;
}

/** Back onto the circle, into [-180, 180). */
function wrapLon(lon) {
  return ((lon + 180) % 360 + 360) % 360 - 180;
}

function vesselAt(hours) {
  const rc = S._clock;
  if (!rc) return null;
  // rc.lon is already unwrapped by routeClock, so this interpolates along
  // the track rather than around the world.
  return {
    lat: interp(rc.hrs, rc.lat, hours),
    lon: wrapLon(interp(rc.hrs, rc.lon, hours)),
  };
}

/** A berg's position and credible radii at an hour into the passage. */
function bergAt(conflict, hours) {
  const t = conflict.track || [];
  // The track begins at lead day 1, so day 0 is the observed anchor. Using
  // the day-1 forecast for T+0 would start every berg a day downstream.
  const lead = [0, ...t.map((p) => p.lead_day * 24)];
  const la = [conflict.anchor_lat ?? conflict.berg_lat, ...t.map((p) => p.lat)];
  const lo = [conflict.anchor_lon ?? conflict.berg_lon, ...t.map((p) => p.lon)];

  const post = conflict.posterior || [];
  const pl = post.map((r) => r.lead_day * 24);
  const r50 = post.map((r) => r.r50_km);
  const r90 = post.map((r) => r.r90_km);
  return {
    lat: interp(lead, la, hours),
    // A berg drifting across the dateline has exactly the same problem as a
    // hull sailing across it.
    lon: wrapLon(interp(lead, unwrapLons(lo), hours)),
    r50: post.length ? interp(pl, r50, hours) : null,
    r90: post.length ? interp(pl, r90, hours) : null,
  };
}

/* --------------------------------------------------------------- render */
/** What every mark on the chart means. Without this the violet circles, the
    severity rings and the red probability wash are three unexplained things
    that happen to all be round. */
function renderChartLegend() {
  const host = document.getElementById('chartLegend');
  if (!host) return;
  const sw = (style) => `<i class="lg__sw" style="${style}"></i>`;
  const berg = cssVar('--berg', '#b98cff');
  const row = (mark, label) => `<div class="lg__row">${mark}<span>${label}</span></div>`;

  host.innerHTML =
    `<div class="lg__grp"><h4>Vessel and track</h4>`
    + row(sw(`background:${routeColour('BALANCED')};height:3px;border-radius:2px`),
          'Chosen corridor, sailed')
    + row(sw(`background:transparent;border-top:2px dashed ${routeColour('BALANCED')};height:0`),
          'Ahead of the hull, and the other profiles')
    + row(`<i class="lg__sw lg__ship" style="border-bottom-color:${cssVar('--map-ink', '#333')}"></i>`,
          'Hull, pointing along its track')
    + row(sw(`background:${cssVar('--wp-from', '#5fe3d0')};border-radius:50%`), 'Origin')
    + row(sw(`background:${cssVar('--wp-to', '#ff6b5a')};border-radius:50%`), 'Destination')
    + `</div>`

    + `<div class="lg__grp"><h4>Icebergs</h4>`
    + row(sw(`background:${berg};border-radius:50%`), 'Tracked berg, drifting')
    + row(sw(`background:${berg}`), 'Tracked berg, grounded')
    + `</div>`

    + `<div class="lg__grp"><h4>Conflict with your passage</h4>`
    + row(sw(`background:${severityColour('critical')};border-radius:50%`),
          'Inside the 50% credible radius')
    + row(sw(`background:${severityColour('warning')};border-radius:50%`),
          'Inside the 90% radius')
    + row(sw(`background:${severityColour('caution')};border-radius:50%`),
          'Clears 90%, but not by much')
    + row(sw(`background:${severityColour('info')};border-radius:50%`), 'Clears comfortably')
    + `</div>`

    + `<div class="lg__grp"><h4>Fields</h4>`
    + `<div class="lg__row"><i class="lg__ramp lg__ramp--ice"></i>`
    + `<span>Sea-ice concentration, 0 to 100%</span></div>`
    + `<div class="lg__row"><i class="lg__ramp lg__ramp--haz"></i>`
    + `<span>P(an iceberg occupies this cell)</span></div></div>`;
}

function paintLegends() {
  // Narrow ramps with end labels only. The full scale is in the legend panel
  // behind the button; a permanent key on the chart should cost as little
  // room as possible.
  const host = document.getElementById('iceLegendBox');
  if (host) iceLegend(host, { width: 104, compact: true });
  const hz = document.getElementById('hazLegend');
  if (hz) {
    hz.innerHTML =
      '<div class="haz-ramp haz-ramp--slim"><i></i><span>0</span><span>1</span></div>';
  }
}

function applyView() {
  if (!map) return;
  const v = S.selected ? vesselAt(S.clock) : null;
  if (S.frame) map.setBounds(boundsAround(S.frame.lon, S.frame.lat, S.frame.km));
  else if (S.view === 'radar' && v) map.setBounds(boundsAround(v.lon, v.lat, S.radarKm));
  else map.setBounds(ANTARCTIC_BOUNDS);
}

function drawHazard() {
  if (!S.hazard?.values || !S.layers.hazard) return;
  const ctx = map.ctx;
  const hazLo = cssVar('--haz-lo', '255,170,140').split(',').map(Number);
  const hazHi = cssVar('--haz-hi', '255,40,20').split(',').map(Number);
  const stride = S.hazard.stride || 3;
  const vals = S.hazard.values;
  ctx.save();
  for (let r = 0; r < vals.length; r++) {
    for (let c = 0; c < vals[r].length; c++) {
      const p = vals[r][c];
      if (p == null || p < 0.02) continue;
      const [x, y] = map.cellPx(r * stride, c * stride);
      const size = 25000 * stride * map.scale;
      // Light to dark on one hue, so the gradient reads as magnitude.
      // One hue, pale to deep, interpolated between the theme's two stops.
      ctx.fillStyle = `rgba(${hazLo.map((v, i) =>
        Math.round(v + (hazHi[i] - v) * p)).join(',')}, ${0.16 + 0.55 * p})`;
      ctx.fillRect(x, y, size + 0.6, size + 0.6);
    }
  }
  ctx.restore();
}


/** Canvas cannot parse `var(--x)` or the `rgb(from ...)` relative syntax, so
    resolve a token to concrete rgba before handing it to a gradient. This bit
    us silently: the credible rings threw on every frame and simply never
    drew. */
const _rgbCache = new Map();
function withAlpha(colour, alpha) {
  let c = colour;
  if (c.startsWith('var(')) {
    const name = c.slice(4, -1).trim();
    if (!_rgbCache.has(name)) _rgbCache.set(name, cssVar(name, '#7fa6c8'));
    c = _rgbCache.get(name);
  }
  c = String(c).trim();
  let r = 127, g = 166, b = 200;
  if (c.startsWith('#')) {
    const h = c.slice(1);
    const full = h.length === 3 ? h.split('').map((x) => x + x).join('') : h;
    r = parseInt(full.slice(0, 2), 16);
    g = parseInt(full.slice(2, 4), 16);
    b = parseInt(full.slice(4, 6), 16);
  } else {
    const m = c.match(/-?\d+(\.\d+)?/g);
    if (m && m.length >= 3) { r = +m[0]; g = +m[1]; b = +m[2]; }
  }
  return `rgba(${r}, ${g}, ${b}, ${Math.max(0, Math.min(1, alpha))})`;
}

/** Credible rings, drawn at the hour the clock is showing. */
function drawRings() {
  if (!S.layers.rings) return;
  const ctx = map.ctx;
  // Only bergs that need a decision get rings. Drawing credible radii around
  // every berg in the catalogue was most of the chart's clutter and none of
  // its meaning.
  const ringed = actionable(S.conflicts);
  for (const c of ringed) {
    const b = bergAt(c, S.clock);
    if (b.lat == null) continue;
    const [x, y] = map.project(b.lon, b.lat);
    const tone = severityColour(c.severity);

    // The keep-out: the berg's own reach plus its position uncertainty plus
    // the configured standoff. This is the zone a diversion is guaranteed not
    // to enter, so it is the one ring a navigator can act on directly.
    if (c.safety_radius_km) {
      const px = c.safety_radius_km * 1000 * map.scale;
      ctx.strokeStyle = withAlpha(tone, 0.55);
      ctx.lineWidth = 1.4;
      ctx.setLineDash([2, 4]);
      ctx.beginPath(); ctx.arc(x, y, px, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
    }

    for (const [r, alpha] of [[b.r90, 0.10], [b.r50, 0.20]]) {
      if (!r) continue;
      const px = r * 1000 * map.scale;
      const g = ctx.createRadialGradient(x, y, Math.max(px * 0.15, 1), x, y, px);
      g.addColorStop(0, withAlpha(tone, alpha * 2.2));
      g.addColorStop(1, withAlpha(tone, 0));
      ctx.fillStyle = g;
      ctx.beginPath(); ctx.arc(x, y, px, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = withAlpha(tone, alpha + 0.22);
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.arc(x, y, px, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
    }
    map.drawIceberg(b.lon, b.lat, {
      lengthKm: c.length_km || 8, grounded: c.is_grounded,
      color: withAlpha(tone, 1),
    });
    ctx.font = '600 10px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.lineWidth = 3;
    ctx.strokeStyle = cssVar('--map-bg', '#04060b');
    ctx.strokeText(c.iceberg_id, x, y - 10);
    ctx.fillStyle = withAlpha(tone, 1);
    ctx.fillText(c.iceberg_id, x, y - 10);
  }
}

function drawRadar(v) {
  const ctx = map.ctx;
  const [cx, cy] = map.project(v.lon, v.lat);
  const ink = cssVar('--map-grat', 'rgba(150,180,210,0.25)');
  const key = cssVar('--map-grat-key', 'rgba(170,200,230,0.45)');
  ctx.save();
  ctx.strokeStyle = ink; ctx.lineWidth = 1;
  for (const km of [100, 200, 300, 400]) {
    const r = km * 1000 * map.scale;
    ctx.setLineDash([3, 4]);
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = key; ctx.font = '10px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`${km}`, cx, cy - r - 4);
  }
  const rMax = 400 * 1000 * map.scale;
  for (let b = 0; b < 360; b += 30) {
    const a = (b - 90) * Math.PI / 180;
    ctx.beginPath(); ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.cos(a) * rMax, cy + Math.sin(a) * rMax); ctx.stroke();
  }
  ctx.fillStyle = key;
  for (const [b, lab] of [[0, 'N'], [90, 'E'], [180, 'S'], [270, 'W']]) {
    const a = (b - 90) * Math.PI / 180;
    ctx.fillText(lab, cx + Math.cos(a) * (rMax + 14),
      cy + Math.sin(a) * (rMax + 14) + 3);
  }
  ctx.restore();
}

function draw() {
  if (!map) return;
  applyView();
  map.resize().clear();

  if (S.layers.ice && S.field?.values) {
    map.drawIce(S.field.values, {
      stride: S.field.stride || 2,
      landMask: (S.field.stride === landStride) ? landMask : null,
    });
  }
  drawHazard();
  if (S.layers.graticule && S.view === 'chart') map.drawGraticule({ labels: true });

  const v = S.selected ? vesselAt(S.clock) : null;
  if (S.view === 'radar' && v) drawRadar(v);

  // Catalogue bergs that are not in conflict: context, drawn quietly. A berg
  // whose conflict clears comfortably is one of them: `drawRings` draws only
  // the actionable ones, so leaving it out here dropped it from the chart.
  if (S.layers.bergs) {
    const flagged = new Set(actionable(S.conflicts).map((c) => c.iceberg_id));
    for (const b of S.bergs) {
      if (b.lon == null || flagged.has(b.iceberg_id)) continue;
      map.drawIceberg(b.lon, b.lat, {
        lengthKm: b.length_km || 8, grounded: !!b.is_grounded,
      });
    }
  }
  drawRings();

  if (S.layers.route && S.options.length) {
    const casing = cssVar('--map-bg', '#04060b');
    for (const o of S.options) {
      if (o === S.selected) continue;
      const p = truePath(o);
      map.drawRoute(p, { color: casing, width: 3.4, glow: false, dash: [5, 4] });
      map.drawRoute(p, { color: routeColour(o.profile),
        width: 1.6, glow: false, dash: [5, 4] });
    }
    // The clear corridor, drawn alongside the planned one and in a colour
    // that belongs to neither weighting, so the two read as a choice rather
    // than as a shade of the same thing. It goes UNDER the planned track: the
    // route you are on stays the most prominent line on the chart.
    // The track a diversion replaced, kept faint so the navigator can see
    // what was given up next to what replaced it.
    if (S.supersededRoute?.waypoints?.length > 1) {
      map.drawRoute(S.supersededRoute.waypoints, {
        color: cssVar('--route-dim', 'rgba(70,95,120,0.55)'),
        width: 1.4, glow: false, dash: [3, 6] });
    }

    if (S.avoid?.found && S.avoid.route?.waypoints?.length > 1) {
      const alt = S.avoid.route.waypoints;
      map.drawRoute(alt, { color: casing, width: 5.0, glow: false });
      map.drawRoute(alt, { color: AVOID_COLOUR(), width: 2.6, glow: false,
        dash: [9, 5] });
    }

    if (S.selected) {
      // Split by TIME, so the solid line ends exactly under the hull.
      const { done, todo } = pathSplitAt(S.clock);
      const col = routeColour(S.selected.profile);
      if (todo.length > 1) {
        map.drawRoute(todo, { color: casing, width: 3.6, glow: false, dash: [4, 4] });
        map.drawRoute(todo, { color: col, width: 1.8, glow: false, dash: [4, 4] });
      }
      if (done.length > 1) {
        map.drawRoute(done, { color: casing, width: 5.5, glow: false });
        map.drawRoute(done, { color: col, width: 3, glow: true });
      }
    }
  }

  const ring = cssVar('--map-bg', '#04060b');
  if (S.origin) map.drawPoint(S.origin.lon, S.origin.lat,
    { r: 6, fill: cssVar('--wp-from', '#5fe3d0'), stroke: ring });
  if (S.destination) map.drawPoint(S.destination.lon, S.destination.lat,
    { r: 6, fill: cssVar('--wp-to', '#ff6b5a'), stroke: ring });
  if (v) map.drawVessel(v.lon, v.lat, { size: 8, heading: headingAt(S.clock) });

  map.drawScaleBar({ km: S.view === 'radar' || S.frame ? 200 : 1000 });
  renderEmptyHint();
}

/** The overlay that tells you what to do next, shown when nothing is planned.

    It used to key off whether both ENDPOINTS were chosen, which is the wrong
    question and got the answer backwards in practice. The console opens on
    Cape Town to Bharati, so both endpoints are set before the page has
    finished loading and the guidance vanished before a first-time user could
    read it. It then reappeared only once an endpoint was cleared, which is
    the one moment it is least wanted: the ice field, the bergs and the
    hazard wash are all still drawn, and the overlay lands on top of them.

    What matters is whether there is a PASSAGE, so that is what it asks. The
    wording follows the state, because "pick a port and a station" is
    unhelpful when a port and a station are already picked and the only thing
    left to do is press the button. */
function renderEmptyHint() {
  const host = document.getElementById('emptyHint');
  if (!host) return;

  if (S.options.length) { host.hidden = true; return; }

  const ready = !!(S.origin && S.destination);
  const body = host.querySelector('.stage__empty-in');
  if (body && !S.live) {
    // With the engine unreachable, "pick a port and press Plan" is an
    // instruction that cannot be followed. Say what the chart is showing
    // and what is missing instead.
    body.innerHTML = '<b>Route engine offline</b>'
      + 'The chart is showing the cached observed ice from the last snapshot. '
      + 'Planning, iceberg conflicts and diversions all need the API; start '
      + 'it with <b>python -m scripts.serve</b> and reload.';
    host.hidden = false;
    return;
  }
  if (body) {
    body.innerHTML = ready
      ? '<b>Ready to plan</b>'
        + 'Press <b>Plan passage</b> to search the cost grid for this hull on '
        + 'this day. The clock below then flies the passage hour by hour: the '
        + 'hull moves, the bergs drift, and their uncertainty grows.'
      : '<b>Set a passage to begin</b>'
        + 'Pick a port and a station on the left, or click the chart twice. '
        + 'The first click sets the origin, the second the destination.';
  }
  host.hidden = false;
}

/* --------------------------------------------------------------- routing */
function invalidate() {
  nextGen();
  stopPlay();
  S.options = []; S.selected = null; S.conflicts = []; S.totalHours = 0;
  S.avoid = null; S.avoidBusy = false; S.override = false;
  S.acked = []; S.diverted = []; S.supersededRoute = null;
  S.dismissedAlerts = new Set(); S._gateKey = null;
  S.voyage = null; S.voyageBusy = false; _lastVoyageView = '';
  S.voyagePending = false; S.voyageWaiting = false;
  S._resumeAfterDecision = false; S._viewBeforeAlert = null; S.deciding = null;
  _lastGate = 'clear';
  busy(false);
  const tolFx = document.getElementById('tolEffect');
  if (tolFx) tolFx.hidden = true;
  const gateHost = document.getElementById('gate');
  if (gateHost) { gateHost.hidden = true; gateHost.innerHTML = ''; }
  S.clock = 0; S._clock = null;
  document.getElementById('routeOpts').innerHTML = '';
  document.getElementById('tradeoff').hidden = true;
  const wi = document.getElementById('whatifPane');
  if (wi) wi.hidden = true;
  document.getElementById('summaryPane').hidden = true;
  const ap = document.getElementById('assessPane');
  if (ap) ap.hidden = true;
  conflictCache.clear();
  S.frame = null;
  document.getElementById('conflictList').innerHTML =
    '<div class="adv-empty">No passage planned.</div>';
  document.getElementById('conflictFoot').hidden = true;
  document.getElementById('conflictN').textContent = '';
  const hint = document.getElementById('routeHint');
  if (hint) {
    hint.hidden = false;
    hint.textContent = 'Plan a passage to compare the three weight profiles '
      + 'on the same ice.';
  }
  renderAdvisories([]);
  renderEmptyHint();
  setClockEnabled(false);
  if (S.view === 'radar') setView('chart');
  draw();
}

const canPlan = () => !!(S.vessel && S.origin && S.destination && S.live);

function refreshPlan() {
  const b = document.getElementById('planBtn');
  if (!b) return;
  b.disabled = !canPlan();
  b.title = S.live ? '' : 'Planning needs the API: python -m scripts.serve';
}

async function planPassage() {
  if (!canPlan()) return;
  const g = nextGen();
  busy(true, 'Searching the cost grid');
  const res = await call('/routes/optimize', { method: 'POST', body: {
    origin: S.origin, destination: S.destination,
    ship_id: S.vessel.ship_id, departure_date: S.depDate, lead_day: 1,
    include_icebergs: true, include_segments: true,
    use_iceberg_posterior: S.usePosterior,
    berg_block_probability: S.tolerance,
  } });
  // Superseded while in flight: a newer plan or an edit owns the screen now.
  if (stale(g)) return;

  const hint = document.getElementById('routeHint');
  if (!res.ok) {
    // Nothing of the passage that was on screen may keep running.
    invalidate();
    if (hint) {
      hint.hidden = false;
      // Only reached now when even a fully relaxed search found nothing,
      // which means land or the domain edge rather than a limit to loosen.
      const code = res.error?.error;
      const head = code === 'DATE_OUTSIDE_DATA' ? 'No ice data for that date.'
        : code === 'SAME_CELL' ? 'Origin and destination coincide.'
        : res.status === 0 ? 'The route engine is unreachable.'
        : 'No route exists.';
      hint.innerHTML = `<b style="color:var(--warn)">${head}</b> `
        + `${res.error?.message || res.error?.detail?.message
          || 'These points are not connected by navigable water inside the '
             + 'analysis domain.'}`;
    }
    setClockEnabled(false);
    draw();
    return;
  }

  S.options = res.data.options || [];
  S.selected = S.options.find((o) => o.profile === 'BALANCED') || S.options[0];
  if (hint) hint.hidden = true;
  busy(false);

  // The route first. It is the answer the navigator asked for, and nothing
  // below changes it, so it is drawn the moment the search returns.
  S._clock = routeClock();
  S.totalHours = S._clock?.total || 0;
  S.clock = 0;
  S._payload = res.data;
  S.override = false;
  S.conflicts = [];
  S.avoid = null;
  setClockEnabled(S.totalHours > 0 && !passageBlocked());
  renderOptions(res.data);
  renderSummary();
  renderWhatIf();
  renderToleranceEffect(res.data);
  renderAdvisories(res.data.advisories || []);
  await syncFieldToClock();
  if (stale(g)) return;
  draw();

  // Then everything that assesses it, in parallel rather than one after
  // another: the bergs and the probability field for the chart, the conflict
  // list, and the voyage engine, which monitors the passage from here on. The
  // clock holds (with "Assessing the route ahead" on the chart) until the
  // engine has checked the route. Only if the engine cannot be reached does
  // the older local conflict alert take over.
  const voyage = startVoyage(0);
  Promise.all([loadBergs(), loadHazard()]).then(() => { if (!stale(g)) draw(); });
  const conflicts = loadConflicts().then(() => {
    if (stale(g)) return;
    renderGate();
    draw();
  });
  voyage.then(async (ok) => {
    if (ok || stale(g)) return;
    await conflicts;
    if (stale(g)) return;
    const watch = watchIds(S.conflicts);
    if (watch.length) fetchAvoidance(watch).then(() => { renderGate(); draw(); });
  });
}

/* The conflicts of a path, kept per path, hull and day: they depend on
   nothing else, and in light ice the three corridors are often one line, so
   choosing another card asks the same question again. Cleared whenever the
   passage is. */
const conflictCache = new Map();
const conflictKey = (o) => `${S.vessel?.ship_id}|${S.depDate}|`
  + JSON.stringify(truePath(o));

async function loadConflicts() {
  if (!S.selected || !S.live) { S.conflicts = []; return; }
  const g = S.gen;
  const sel = S.selected;
  const key = conflictKey(sel);
  let res = conflictCache.get(key);
  if (!res) {
    res = await call('/routes/conflicts', { method: 'POST', body: {
      // The exact path, every cell of it. Two reasons not to simplify: the
      // waypoint list strays up to 47 km from the routed line, and the
      // endpoint re-scores whatever it is sent, so any thinning gives it a
      // different timeline and its CPA and TCPA stop agreeing with the clock
      // on screen.
      waypoints: truePath(S.selected).map((w) => ({ lon: w[0], lat: w[1] })),
      ship_id: S.vessel.ship_id, departure_date: S.depDate, lead_day: 1,
      max_bergs: 6,
    } });
    if (res.ok) conflictCache.set(key, res);
  }
  // Conflicts for a corridor that is no longer selected describe a passage
  // this ship is not making.
  if (stale(g) || S.selected !== sel) return;
  S.conflicts = res.ok ? (res.data.conflicts || []) : [];
  renderConflicts(res.ok ? res.data : null);
  renderFieldTags();
}

/* ------------------------------------------------------------- rendering */
function etaFor(hours) {
  const base = new Date(`${S.depDate}T08:00:00Z`);
  return new Date(base.getTime() + hours * 3600 * 1000);
}
/** A duration the way a navigator says it: "40 min", "3 h 10", "2 d 22 h".

    Precision drops as the span grows, because it stops carrying meaning:
    nobody plans a nine-day passage to the minute, and "214 h 26" reads as
    noise where "8 d 22 h" reads as a week and a bit. */
function fmtDur(hours) {
  const h = Math.abs(hours);
  if (h < 1) return `${Math.round(h * 60)} min`;
  if (h < 24) {
    const whole = Math.floor(h);
    const mins = Math.round((h - whole) * 60);
    return mins ? `${whole} h ${String(mins).padStart(2, '0')}` : `${whole} h`;
  }
  const days = Math.floor(h / 24);
  const rem = Math.round(h - days * 24);
  return rem ? `${days} d ${rem} h` : `${days} d`;
}

const fmtEta = (d) => d.toLocaleString('en-GB', {
  day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit',
  timeZone: 'UTC' });
const fmtDay = (d) => d.toLocaleString('en-GB', {
  day: 'numeric', month: 'short', timeZone: 'UTC' });
const fmtClock = (d) => d.toLocaleString('en-GB', {
  hour: '2-digit', minute: '2-digit', timeZone: 'UTC' });

/** The selected route: its arrival day, then its assessment. */
function renderSummary() {
  const pane = document.getElementById('summaryPane');
  const o = S.selected;
  if (!pane || !o) { if (pane) pane.hidden = true; renderAssessment(); return; }
  pane.hidden = false;
  const eta = document.getElementById('sumEta');
  eta.textContent = fmtDay(etaFor(o.duration_hours));
  eta.title = `${fmtEta(etaFor(o.duration_hours))} UTC`;
  renderAssessment();
}

function renderNow() {
  const n = document.getElementById('sumNow');
  if (!n) return;
  const v = vesselAt(S.clock);
  if (!v) { n.textContent = ''; return; }
  const remain = Math.max(0, S.totalHours - S.clock);
  const next = S.conflicts.find((c) => c.tcpa_hours >= S.clock);
  n.innerHTML =
    `<span>position</span><b>${Math.abs(v.lat).toFixed(2)}S `
    + `${Math.abs(v.lon).toFixed(2)}${v.lon < 0 ? 'W' : 'E'}</b>`
    + `<span>remaining</span><b>${fmt(remain, 0)} h</b>`
    + (next ? `<span>next CPA</span><b style="color:${severityColour(next.severity)}">`
        + `${next.iceberg_id} in ${fmt(next.tcpa_hours - S.clock, 0)} h</b>` : '');
}

function renderOptions(payload) {
  const host = document.getElementById('routeOpts');
  host.innerHTML = '';

  // Time is compared between the corridors on offer, the way a driver is told
  // one route is "6 min slower" than another. Fuel is compared against the
  // CONVENTIONAL passage instead - planned on climatology, sailed into the
  // field that verified - because "saves 4 t" only means anything against the
  // passage that would otherwise have been made. Both baselines are real
  // navigable routes under the same land mask and the same ice-class limit.
  const fastest = S.options.length
    ? Math.min(...S.options.map((o) => o.duration_hours)) : 0;
  const slowest = S.options.length
    ? Math.max(...S.options.map((o) => o.duration_hours)) : 0;
  // When every corridor takes the same time there is no "fastest" to name,
  // and tagging all three of them as the fastest is just noise.
  const timesDiffer = (slowest - fastest) >= 0.05;

  for (const o of S.options) {
    const isAdvisory = o.profile === 'ADVISORY';
    const colour = isAdvisory ? severityColour('critical') : routeColour(o.profile);
    const label = routeLabel(o);
    const node = el('div', { class: 'opt' + (o === S.selected ? ' is-on' : '')
      + (isAdvisory ? ' opt--advisory' : '') });

    const slower = o.duration_hours - fastest;
    const timeTag = !timesDiffer ? ''
      : slower < 0.05 ? 'quickest' : `${fmtDur(slower)} slower`;

    // Fuel and CO2 saved against the conventional passage: the two figures
    // the cards are compared on, so they are the prominent ones.
    const sv = savingOf(o);
    const tone = !sv ? '' : sv.fuel > 0.05 ? ' opt__v--save'
      : sv.fuel < -0.05 ? ' opt__v--cost' : '';
    const fuelTxt = sv ? `${signedFig(sv.fuel, 1).replace(/^\+/, '')} t` : 'n/a';
    const co2Txt = sv ? `${signedFig(sv.co2, 1).replace(/^\+/, '')} t` : 'n/a';
    const saveTip = sv
      ? `Against the conventional passage: planned on the seasonal average, sailed `
        + `into the ice that verified. ${CO2_NOTE}`
      : 'No conventional passage to measure a saving against for this hull on this date.';
    const eta = etaFor(o.duration_hours);
    const status = isAdvisory ? 'found by lifting this hull’s limits'
      : o.rerouted ? `rerouted ${reroutedWhen(o)}, clear of the hazard and its safety zone`
      : timeTag;

    node.title = isAdvisory ? '' : o.rerouted ? 'Weights: risk 70 / fuel 20 / time 10'
      : (PROFILE_WHY[o.profile] ? `Weights: ${PROFILE_WHY[o.profile]}` : '');
    node.innerHTML =
      `<div class="opt__h"><span class="opt__n" style="color:${colour}">`
      + `${label}</span>`
      + `<span class="opt__band" style="color:${riskColorCss(o.risk_score)};`
      + `background:rgb(from ${riskColorCss(o.risk_score)} r g b / 0.14)">`
      + `${riskBand(o.risk_score)} ${fmt(o.risk_score, 0)}</span></div>`
      + `<div class="opt__g opt__g--cmp">`
      + `<div><span>ETA</span><b>${fmtDay(eta)}</b><i>${fmtClock(eta)} UTC</i></div>`
      + `<div title="${attrText(saveTip)}"><span>Fuel saved</span>`
      + `<b class="opt__v${tone}">${fuelTxt}</b>`
      + `<i>${sv ? `${fmt(sv.pct, 1)}%` : ''}</i></div>`
      + `<div title="${attrText(saveTip)}"><span>CO₂ saved</span>`
      + `<b class="opt__v${tone}">${co2Txt}</b></div></div>`
      + (status ? `<div class="opt__st">${status}</div>` : '');

    node.addEventListener('click', async () => {
      nextGen();
      S.avoidBusy = false;
      S.selected = o;
      S.override = false;
      S._clock = routeClock();
      S.totalHours = S._clock?.total || 0;
      S.clock = Math.min(S.clock, S.totalHours);
      renderOptions(payload); renderSummary(); renderWhatIf();
      const cached = conflictCache.has(conflictKey(o));
      if (!cached) busy(true, 'Rechecking conflicts');
      await loadConflicts();
      if (!cached) busy(false);
      S.avoid = null;
      // Choosing a corridor is a navigator decision: monitoring restarts on
      // it, caught up to the clock the passage is already at.
      const g = S.gen;
      startVoyage(S.clock).then((ok) => {
        if (ok || stale(g)) return;
        const watch = watchIds(S.conflicts);
        if (watch.length) fetchAvoidance(watch).then(() => { renderGate(); draw(); });
      });
      renderGate();
      setClockEnabled(S.totalHours > 0 && !passageBlocked());
      draw();
    });
    host.appendChild(node);
  }

  renderRelaxationNote(payload);
  renderBaselineNote(payload);

  const to = document.getElementById('tradeoff');
  to.hidden = false;
  // After a diversion the departure comparison no longer describes the
  // options on offer; say what the safest route now is instead.
  // After a diversion the card says when and why it was rerouted; what is
  // left to say is that the other corridors are the ones from departure.
  const rerouted = S.options.find((o) => o.rerouted);
  if (rerouted) {
    const others = S.options.filter((o) => !o.rerouted && o.profile !== 'ADVISORY')
      .map((o) => `<b>${routeLabel(o)}</b>`);
    to.hidden = !others.length;
    to.innerHTML = others.length ? `${others.join(' and ')} `
      + `${others.length > 1 ? 'are' : 'is'} as planned at departure.` : '';
    return;
  }
  // The spread between the corridors, when there is one. Identical corridors
  // show identical cards, and that is the whole statement.
  const cmp = payload.comparison || {};
  const spread = cmp.fuel_spread_tonnes ?? 0;
  to.hidden = spread < 0.05;
  to.innerHTML = spread < 0.05 ? ''
    : `spread ${fmt(cmp.distance_spread_km, 0)} km &middot; `
      + `${fmt(cmp.hours_spread, 1)} h &middot; ${fmt(spread, 2)} t fuel &middot; `
      + `${fmt(cmp.co2_spread_tonnes, 2)} t CO₂`;
}

/** The closure, when there was no legal corridor and one was found anyway.

    This is the case that used to be a flat refusal. The route now shown is
    advisory: it exists because the iceberg exclusion and, if that was not
    enough, the ice-class limit were lifted to find it. Saying so loudly is
    the entire point - a track the hull cannot legally transit must never sit
    on the chart looking like the other three. */
function renderRelaxationNote(payload) {
  const r = payload?.relaxation;
  const host = document.getElementById('routeOpts');
  if (!host || !r?.found) return;

  const unsailable = r.blocked_cells > 0;
  const node = el('div', {
    class: 'relax-note' + (unsailable ? ' relax-note--severe' : ''),
  });
  node.innerHTML =
    `<b>${unsailable
      ? 'Advisory route: this hull cannot sail it'
      : 'No corridor at your iceberg tolerance'}</b>`
    + `<span class="relax-note__why">${r.reason}</span>`
    + `<span class="relax-note__lift mono">lifted: ${r.relaxed.join(' &middot; ')}</span>`
    + (unsailable
      ? `<span class="relax-note__fig mono">${fmt(r.blocked_km, 0)} km above `
        + `the ${fmt(r.vessel_limit * 100, 0)}% limit &middot; peaks at `
        + `${fmt(r.worst_sic * 100, 0)}%</span>`
      : '');
  host.appendChild(node);
}

/** Say plainly what the fuel saving is measured against, or why there is none. */
function renderBaselineNote(payload) {
  const b = payload?.baseline;
  const host = document.getElementById('routeOpts');
  if (!host || !b) return;
  const note = el('div', { class: 'baseline-note' });

  if (!b.available) {
    note.innerHTML = `<b>No saving to quote.</b> On the seasonal average for `
      + `this date there is no route for this hull at all. This leg is only `
      + `plannable because the forecast shows where the ice actually is.`;
  } else {
    note.innerHTML =
      `<b>Compared with planning the old way</b>`
      + `<span class="baseline-note__fig mono">${fmt(b.distance_km, 0)} km`
      + ` &middot; ${fmt(b.fuel_tonnes, 1)} t fuel`
      + ` &middot; ${fmt(b.co2_tonnes, 1)} t CO₂`
      + ` &middot; ${fmt(b.duration_hours, 0)} h</span>`
      + `<span class="baseline-note__sub">the passage you would sail from the `
      + `seasonal average instead of today's forecast. A real route, same `
      + `hull limits, same coastline.</span>`
      + (b.beset_cells > 0
        ? `<span class="baseline-note__beset">That route hits ice this hull `
          + `cannot enter in ${b.beset_cells} place`
          + `${b.beset_cells > 1 ? 's' : ''}. Its fuel figure is a floor: the `
          + `real cost there is escort, delay, or getting stuck.</span>`
        : '');
  }
  host.appendChild(note);
}

/** Whether the iceberg tolerance is doing anything on this corridor. */
function renderToleranceEffect(payload) {
  const host = document.getElementById('tolEffect');
  if (!host) return;
  const o = payload.options?.[0];
  const closest = o?.closest_iceberg_km;
  if (!S.usePosterior) {
    host.textContent = 'Posterior planning is off, so this setting is inactive.';
    host.hidden = false;
    return;
  }
  // 400 km is the cap on the iceberg distance field: at that value nothing
  // was found within range at all.
  if (closest == null || closest >= 399) {
    host.textContent = 'No tracked iceberg is within range of this corridor, '
      + 'so the tolerance does not bind here. It will on a route that passes '
      + 'through the berg field.';
  } else {
    host.textContent = `Closest berg to this corridor: ${fmt(closest, 0)} km. `
      + `Cells above P=${S.tolerance.toFixed(2)} are blocked.`;
  }
  host.hidden = false;
}

function renderConflicts(payload) {
  const host = document.getElementById('conflictList');
  const foot = document.getElementById('conflictFoot');
  const n = document.getElementById('conflictN');
  if (!host) return;

  // Only bergs that need a decision are listed. The ones that clear their
  // safety zone are still drawn on the chart, and still counted here, but
  // they are not presented as things to act on.
  const live = actionable(S.conflicts);
  const quiet = S.conflicts.length - live.length;

  n.textContent = live.length ? String(live.length) : '';
  if (!live.length) {
    host.innerHTML = payload || quiet
      ? '<div class="adv-empty">None</div>'
      : '<div class="adv-empty">No passage planned.</div>';
    foot.hidden = true;
    return;
  }

  host.innerHTML = live.map((c) => {
    const col = severityColour(c.severity);
    const rings = (c.r50_km && c.r90_km)
      ? `r50 ${fmt(c.r50_km, 0)} · r90 ${fmt(c.r90_km, 0)} km` : 'no posterior';
    return `<button class="cf" style="border-left-color:${col}" `
      + `data-t="${c.tcpa_hours}">`
      + `<div class="cf__h"><b>${c.iceberg_id}</b>`
      + `<span style="color:${col}">${c.severity}</span></div>`
      + `<div class="cf__g mono">`
      + `<div><span>CPA</span><b>${fmt(c.cpa_km, 0)} km</b></div>`
      + `<div><span>TCPA</span><b>T+${fmt(c.tcpa_hours, 0)} h</b></div>`
      + `<div><span>size</span><b>${fmt(c.length_km, 0)}x${fmt(c.width_km, 0)} km</b></div>`
      + `</div>`
      + `<div class="cf__r mono">keep-out ${fmt(c.safety_radius_km, 0)} km `
      + `&middot; ${rings}${c.is_grounded ? ' &middot; grounded' : ''}</div>`
      + `</button>`;
  }).join('');

  for (const b of host.querySelectorAll('.cf')) {
    b.addEventListener('click', () => {
      // Jump the clock to the closest approach and switch to the bridge view.
      S.clock = clamp(+b.dataset.t, 0, S.totalHours);
      monitor();
      syncClockUI(); setView('radar'); syncFieldToClock().then(draw);
    });
  }

  // The worst conflict drives the gate banner over the chart, which owns the
  // Divert and Accept actions. Repeating them here would give a navigator two
  // places to make the same decision and two chances to make it differently.
  const worst = live[0];
  foot.hidden = false;
  foot.innerHTML = worst.inside_safety
    ? `<b style="color:${severityColour(worst.severity)}">${worst.iceberg_id} `
      + `is inside your ${fmt(worst.safety_radius_km, 0)} km keep-out.</b> `
      + `${worst.note} `
      + `<span class="cf-foot__ptr">Decide on the chart above.</span>`
    : `${worst.note}`;
}

/** Fetch a corridor that keeps clear of the named bergs, and verify it.

    This replaces what used to happen here, which was to nudge the global
    iceberg tolerance down a notch and plan again. That was never avoidance:
    it shrank every corridor on the chart at once, it could close a passage
    that was never in question, and because nothing in it was keyed to the
    berg that raised the warning it could hand back a route with that same
    berg still inside its credible radius.

    /routes/avoid builds a hard exclusion from the berg's own forecast track,
    plans against it, and then puts the result back through the same
    space-time conflict check that raised the warning. It only answers
    `found` once that check agrees the berg is clear. */
/** Where a diversion starts: the hull, or the origin before departure. */
function hullPoint() {
  const here = (S.clock > 0 && S.selected) ? vesselAt(S.clock) : null;
  return here ? { lat: here.lat, lon: here.lon }
    : { lat: S.origin.lat, lon: S.origin.lon };
}

const avoidKey = (ids, from) => `${ids.slice().sort().join(',')}@`
  + `${from.lat.toFixed(2)},${from.lon.toFixed(2)}`;

/** The legs already sailed, departure to the hull, cut exactly at the hull. */
function sailedSegments(hours) {
  const out = [];
  let t = 0;
  for (const s of S.selected?.segments || []) {
    const h = s.hours || 0;
    if (t + h <= hours + 1e-9) { out.push(s); t += h; continue; }
    if (hours > t + 1e-9 && h > 0) {
      const f = (hours - t) / h;
      const p = vesselAt(hours);
      out.push({ ...s, to_lat: p.lat, to_lon: p.lon, hours: hours - t,
        distance_km: (s.distance_km || 0) * f, fuel_tonnes: (s.fuel_tonnes || 0) * f });
    }
    break;
  }
  return out;
}

async function fetchAvoidance(ids) {
  if (!ids.length || !S.origin || !S.destination || !S.live) {
    S.avoid = null;
    return;
  }
  // From where the hull IS, not from where the passage began. A diversion
  // computed from the departure port would hand back a track the ship has
  // already sailed past the start of.
  const from = hullPoint();
  const key = avoidKey(ids, from);
  if (S.avoid && S.avoid._key === key) return;   // already have this one

  const g = S.gen;
  S.avoidBusy = true;
  renderGate();
  // Mid-passage, the part already sailed goes with the request, and what
  // comes back is the whole voyage: that part unchanged, then the diversion,
  // scored as one route. The clock, the ETA and every figure on the card
  // then describe the route actually being sailed.
  const sailed = S.clock > 0 ? sailedSegments(S.clock) : [];
  const res = await call('/routes/avoid', { method: 'POST', body: {
    origin: from,
    destination: { lat: S.destination.lat, lon: S.destination.lon },
    ship_id: S.vessel.ship_id, iceberg_ids: ids,
    departure_date: S.depDate, lead_day: 1, profile: 'SAFETY_FIRST',
    // The passage clock is built from segments, not from waypoints. Without
    // them a diverted route has no timeline, so the hull cannot be flown
    // along the very track the navigator just chose.
    include_segments: true,
    ...(sailed.length ? { sailed_segments: sailed } : {}),
  } });
  if (stale(g)) return;          // the passage it was for has been replaced
  S.avoidBusy = false;
  S.avoid = res.ok ? { ...res.data, _key: key, _ids: ids.slice(), _from: from } : null;
}

/** Take the avoidance corridor as the planned passage: the fallback Divert,
    used only when the voyage engine cannot be reached. Like the engine's, it
    takes only a route VERIFIED clear of the berg and its safety zone, and
    that route becomes the passage's safest route. */
async function divert() {
  if (voyageLive()) { await voyageDecide(true); return; }
  if (!S.avoid?.found || !S.avoid.route) return;
  const wasPlaying = S.playing;

  // A corridor prepared earlier may start behind the hull. Plan it again
  // from where the hull is, so the passage carries on from there.
  const wanted = S.avoid._ids || S.avoid.avoided_ids || [];
  if (S.avoid._key !== avoidKey(wanted, hullPoint())) {
    const g = S.gen;
    stopPlay();
    busy(true, 'Planning from the vessel’s position');
    await fetchAvoidance(wanted);
    busy(false);
    if (stale(g)) return;                 // a new passage owns the screen now
    if (!S.avoid?.found || !S.avoid.route) {
      renderGate();
      if (wasPlaying && !passageBlocked()) startPlay();
      return;
    }
  }

  const ids = (S.avoid.avoided_ids || []).join(', ');
  const o = S.selected;
  const a = S.avoid.route;
  const dD = a.distance_km - (o?.distance_km ?? a.distance_km);
  const dF = a.fuel_tonnes - (o?.fuel_tonnes ?? a.fuel_tonnes);
  const dC = a.co2_tonnes - (o?.co2_tonnes ?? a.co2_tonnes);
  const dH = a.duration_hours - (o?.duration_hours ?? a.duration_hours);

  // Keep the track being replaced so the chart can show what was given up
  // alongside what replaced it.
  S.supersededRoute = o ? { waypoints: truePath(o), profile: o.profile } : null;

  nextGen();
  installReroutedSafest({ ...a, profile: 'SAFETY_FIRST', rerouted: true,
    reroutedAt: S.clock, saving: {} });
  S.override = false;
  S.diverted = [...new Set([...S.diverted, ...(S.avoid.avoided_ids || [])])];
  S.avoid = null;
  // The conflicts on file were computed against the track just replaced, so
  // they describe a passage this ship is no longer making. Holding on to
  // them keeps the alert up for a berg the new route was built to avoid.
  // `refreshHazards` repopulates them against the track actually being
  // sailed, and the gate comes straight back if there is still something
  // to say.
  S.conflicts = [];

  // The new track is already planned and already verified clear by the
  // server before it was offered, so the passage takes it immediately.
  // Blocking the console on a second opinion here made the navigator wait
  // through a spinner to be told what they had just been told.
  S._clock = routeClock();
  S.totalHours = S._clock?.total || 0;
  S.clock = Math.min(S.clock, S.totalHours);

  const free = Math.abs(dD) < 1 && Math.abs(dF) < 0.05 && Math.abs(dH) < 0.05;
  const cost = free
    ? 'No extra distance or fuel.'
    : `${costLine(dD, dF, dC, dH)}.`;
  toast(`Now on ${SAFEST_REROUTED}`, `Clear of ${ids}. ${cost} Carrying on.`);

  renderOptions(S._payload || {});
  renderSummary();
  renderWhatIf();
  renderGate();
  renderFieldTags();
  setClockEnabled(S.totalHours > 0 && !passageBlocked());
  await syncFieldToClock();
  draw();

  // The passage keeps going. If it was under way when the hazard stopped it,
  // it resumes on its own: the navigator made the decision, and having to
  // press play again is a second decision nobody asked for.
  if (wasPlaying && !passageBlocked()) startPlay();

  // The re-check still happens, just not in the navigator's way. If it turns
  // up something the exclusion did not cover, the gate raises it the moment
  // it knows, exactly as it would have mid-passage.
  refreshHazards();
}

/** Re-check conflicts and prepare a corridor, without blocking anything.

    Everything the alert needs is fetched ahead of time and off the critical
    path. The console never shows a spinner for work the navigator did not
    ask to wait for. */
async function refreshHazards() {
  if (S._refreshing) return;
  S._refreshing = true;
  try {
    await loadConflicts();
    const watch = watchIds(S.conflicts);
    if (watch.length) await fetchAvoidance(watch);
    else S.avoid = null;
  } finally {
    S._refreshing = false;
  }
  S._clock = routeClock();
  S.totalHours = S._clock?.total || 0;
  setClockEnabled(S.totalHours > 0 && !passageBlocked());
  renderGate();
  renderFieldTags();
  draw();
}

/** A message that says what happened and then gets out of the way. */
let _toastTimer = null;
function toast(title, detail) {
  const host = document.getElementById('toast');
  if (!host) return;
  host.innerHTML = `<b>${title}</b>${detail ? `<span>${detail}</span>` : ''}`;
  host.hidden = false;
  // Restart the animation even if a previous toast is still showing.
  host.classList.remove('toast--in');
  void host.offsetWidth;
  host.classList.add('toast--in');
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => {
    host.classList.remove('toast--in');
    setTimeout(() => { host.hidden = true; }, 350);
  }, 4200);
}

/** The hazard alert: what is ahead, and the navigator's two doors.

    The alert is raised by monitoring, not by planning: it appears when a
    berg that is still AHEAD of the hull sits inside its safety zone, and it
    is re-evaluated whenever the passage clock moves. The two doors are the
    whole point - the console never diverts on its own, and it never
    quietly proceeds either. */
function renderGate() {
  if (voyageLive()) { renderVoyageGate(); return; }
  const host = document.getElementById('gate');
  if (!host) return;
  const lvl = gateLevel(S.conflicts);

  // While the voyage engine is assessing the route it is the authority; the
  // older local alert would only flash up and be replaced, with a Continue
  // button of its own. It stays in charge only if the engine cannot answer.
  if (lvl === 'clear' || !S.selected || S.voyagePending) {
    host.hidden = true;
    host.innerHTML = '';
    return;
  }

  const live = liveHazards(S.conflicts);
  const worst = live.find((c) => c.severity === 'critical')
    || live.find((c) => c.severity === 'warning')
    || live[0];
  const ids = watchIds(S.conflicts);
  const tone = severityColour(lvl === 'danger' ? 'critical'
    : lvl === 'warning' ? 'warning' : 'caution');

  const eta = fmtDur(Math.max(worst.tcpa_hours - S.clock, 0));
  const others = live.length - 1;

  const head = lvl === 'caution'
    ? `${worst.iceberg_id} closing on the route`
    : `Iceberg ahead on the current route`;

  const body = lvl === 'danger'
    ? `<strong>${worst.iceberg_id}</strong> (${fmt(worst.length_km, 0)} km across): `
      + `${CPA} <strong>${fmt(worst.cpa_km, 0)} km</strong>, ${TCPA} <strong>${eta}</strong>, `
      + `inside its ${fmt(worst.safety_radius_km, 0)} km keep-out and inside the 50% `
      + `radius, where the ice is more likely than not between you and where `
      + `you think it is. A berg this size also plugs the pack and compacts ice `
      + `against itself, which is how a ship gets beset rather than merely close.`
    : lvl === 'warning'
      ? `<strong>${worst.iceberg_id}</strong> (${fmt(worst.length_km, 0)} km across): `
        + `${CPA} <strong>${fmt(worst.cpa_km, 0)} km</strong>, ${TCPA} <strong>${eta}</strong>, `
        + `inside its ${fmt(worst.safety_radius_km, 0)} km keep-out. The clock is held `
        + `until you decide.`
      : `<strong>${worst.iceberg_id}</strong>: ${CPA} ${fmt(worst.cpa_km, 0)} km, `
        + `${TCPA} ${eta}. It clears the keep-out, but not by much. A clear corridor `
        + `is being prepared now so it is ready before you need it.`;

  const more = others > 0
    ? `<span class="gate__more">${others} other hazard`
      + `${others > 1 ? 's' : ''} ahead.</span>` : '';

  let actions = '';
  if (S.avoidBusy) {
    actions = `<span class="gate__wait"><span class="spin"></span>`
      + `Finding a route clear of ${ids.join(', ')}</span>`;
  } else if (S.avoid?.found && S.avoid.route) {
    const a = S.avoid.route;
    const o = S.selected;
    const dD = a.distance_km - o.distance_km;
    const dF = a.fuel_tonnes - o.fuel_tonnes;
    const dC = a.co2_tonnes - o.co2_tonnes;
    const dH = a.duration_hours - o.duration_hours;
    const free = Math.abs(dD) < 1 && Math.abs(dF) < 0.05 && Math.abs(dH) < 0.05;
    actions = `<button class="gate__go" id="gateDivert" type="button">`
      + `Divert`
      + `<em>${free ? 'no extra distance or fuel' : costLine(dD, dF, dC, dH)}</em></button>`;
  } else if (S.avoid?.partial) {
    // Nothing clears the berg and its safety zone. The widest berth there is
    // still passes inside it, so it is not a diversion and is not offered as
    // one: a Divert always leads to a route that keeps out of the zone.
    actions = `<span class="gate__none"><b>No route clears it and its safety `
      + `zone.</b> The widest berth available passes `
      + `${fmt(S.avoid.achieved_km, 0)} km off, inside the zone.</span>`;
  } else if (S.avoid && !S.avoid.found) {
    actions = `<span class="gate__none"><b>No route around it.</b> `
      + `${S.avoid.reason || ''}</span>`;
  }

  const second = lvl === 'danger'
    ? `<span class="gate__locked">Cannot continue at this severity.</span>`
    : `<button class="gate__alt" id="gateAccept" type="button">`
      + `Continue current route</button>`;

  const key = ['local', lvl, ids.join(',')].join('|');
  if (gateDismissed(key)) { hideGate(host); return; }

  host.hidden = false;
  host.style.setProperty('--gate-tone', tone);
  host.innerHTML =
    `<div class="gate__k" style="color:${tone}">`
    + `${lvl === 'caution' ? 'CLOSING' : lvl === 'warning' ? 'HAZARD' : 'DANGER'}`
    + `</div>`
    + `<div class="gate__main"><b>${head}</b><p>${body}</p>`
    + `<div class="gate__acts">${actions}${second}${more}</div></div>${DISMISS_BTN}`;

  const go = document.getElementById('gateDivert');
  if (go) go.addEventListener('click', divert);
  const acc = document.getElementById('gateAccept');
  if (acc) acc.addEventListener('click', acceptWarning);
  wireDismiss();
}

/** CONTINUE CURRENT ROUTE. The human decision, recorded, never assumed.

    The route is untouched. The bergs just decided about are marked
    acknowledged so the same question is not asked again, but they stay on
    the chart and stay in the conflict list, and monitoring carries on: any
    OTHER hazard ahead raises a fresh decision of its own. Nothing here ever
    overrides the navigator, and nothing re-decides on their behalf. */
function acceptWarning() {
  if (voyageLive()) { voyageDecide(false); return; }
  if (gateLevel(S.conflicts) === 'danger') return;   // not continuable
  const decided = liveHazards(S.conflicts).map((c) => c.iceberg_id);
  S.acked = [...new Set([...S.acked, ...decided])];
  S.override = true;
  console.warn(`[POLARIS] ${new Date().toISOString()} CONTINUE: navigator `
    + `elected to hold the current route past ${decided.join(', ')}. `
    + `Route unchanged; monitoring continues.`);
  // Drop the prepared corridor: it was for the bergs just waved through.
  S.avoid = null;
  setClockEnabled(S.totalHours > 0 && !passageBlocked());
  renderGate();
  renderConflicts(null);
  renderFieldTags();
  draw();
}

function renderAdvisories(list) {
  const host = document.getElementById('advList');
  if (!host) return;
  if (!list.length) {
    host.innerHTML = '<div class="adv-empty">No advisories.</div>';
    return;
  }
  // One line each, opened for the full message. The Shokalskiy comparison,
  // where an advisory makes it, stays in view under its title.
  const seen = new Map();
  for (const a of list) if (!seen.has(a.code)) seen.set(a.code, a);
  host.innerHTML = [...seen.values()].map((a) => {
    const c = severityColour(a.severity);
    const msg = String(a.message || '');
    const sho = (msg.match(/[^.]*Shokalskiy[^.]*\./) || [])[0] || '';
    const rest = sho ? msg.replace(sho, '').replace(/\s{2,}/g, ' ').trim() : msg;
    return `<details class="adv" style="border-left-color:${c}">`
      + `<summary><span class="adv__c" style="color:${c}">${a.code}</span>`
      + `<span class="adv__t">${a.title}</span>`
      + (sho ? `<span class="adv__s">${sho.trim()}</span>` : '') + `</summary>`
      + (rest ? `<div class="adv__m">${rest}</div>` : '') + `</details>`;
  }).join('');
}

function renderDiagnostics(health) {
  const prov = document.getElementById('provList');
  const rows = S.snapshot?.provenance || [];
  if (prov) {
    prov.innerHTML = rows.map((r) => {
      const real = r.status === 'real';
      return `<div class="prov ${real ? 'is-real' : 'is-stand'}">`
        + `<b>${r.layer}</b><span>${r.source}</span>`
        + `<em>${real ? 'real' : r.status}</em>`
        + `<small>${r.detail || ''}</small></div>`;
    }).join('');
  }
  const back = document.getElementById('diagBackend');
  if (back) {
    back.innerHTML = S.live && health
      ? `<div><span>status</span><span>${health.status}</span></div>`
        + `<div><span>store</span><span>${health.store?.days ?? '-'} days</span></div>`
        + (health.store?.nrt
          ? `<div><span>data</span><span>near-real-time, forecast from `
            + `${health.store.nrt.forecast_from}</span></div>` : '')
        + `<div><span>sea-ice model</span><span>${health.seaice_model?.version || 'none'}</span></div>`
        + `<div><span>drift model</span><span>${health.drift_model?.version || 'none'}</span></div>`
      : `<div><span>status</span><span>API unreachable, using the exported `
        + `snapshot. Planning and conflicts need the backend.</span></div>`;
  }
}

/* ------------------------------------------------------------ the clock */
function setClockEnabled(on) {
  const r = document.getElementById('clockRange');
  const p = document.getElementById('playBtn');
  r.disabled = !on; p.disabled = !on;
  r.max = String(Math.max(1, Math.round(S.totalHours)));
  const marks = document.getElementById('clockMarks');
  if (marks) {
    marks.innerHTML = on
      ? Array.from({ length: Math.min(8, Math.ceil(S.totalHours / 24) + 1) },
          (_, i) => `<span>D${i}</span>`).join('')
      : '';
  }
  syncClockUI();
}

function syncClockUI() {
  document.getElementById('clockRange').value = String(S.clock);
  document.getElementById('clockT').textContent = `T+${fmt(S.clock, 0)}h`;
  const when = document.getElementById('clockWhen');
  when.textContent = S.totalHours
    ? `${fmtEta(etaFor(S.clock))} UTC · day ${Math.floor(S.clock / 24) + 1}`
    : 'plan a passage';
  renderNow();
}

/** Keep the ice field in step with the hour the clock shows. */
async function syncFieldToClock() {
  if (!S.totalHours) return;
  const lead = clamp(Math.round(S.clock / 24), 0, 7);
  if (lead !== S.fieldLead) await loadField(lead);
}

/** Continuous hazard monitoring against the route being followed.

    Called as the passage clock advances. When a berg that is still ahead of
    the hull moves inside its keep-out, the passage stops itself and the
    alert is raised; the navigator then chooses. It never diverts on its own
    and it never proceeds on its own. A clear corridor is fetched in the
    background so that when the question is asked, the answer is ready. */
let _lastGate = 'clear';
function monitor() {
  if (S.voyagePending) {
    if (S.clock > S.voyagePendingAt) S.clock = S.voyagePendingAt;
    return false;
  }
  if (voyageLive()) return voyageMonitor();
  const lvl = gateLevel(S.conflicts);

  if (lvl !== _lastGate) {
    _lastGate = lvl;
    renderGate();
    renderConflicts(null);
    renderFieldTags();
    if (lvl !== 'clear' && !S.avoid && !S.avoidBusy) {
      const watch = watchIds(S.conflicts);
      if (watch.length) fetchAvoidance(watch).then(renderGate);
    }
  }

  if (passageBlocked()) {
    stopPlay();
    setClockEnabled(false);
    renderGate();
    return true;
  }
  return false;
}

function startPlay() {
  if (S.playing || !S.totalHours) return;
  // A pause you can scrub past is not a pause. The gate holds the clock until
  // the berg is cleared or the warning is deliberately accepted.
  if (passageBlocked()) {
    undismissCurrentGate();
    renderGate();
    renderFieldTags();
    const host = document.getElementById('gate');
    if (host) {
      host.classList.remove('gate--nudge');
      void host.offsetWidth;            // restart the animation
      host.classList.add('gate--nudge');
    }
    return;
  }
  // Pressing play at the end of the passage used to advance one frame, hit
  // the end and stop again, so the timelapse could only be replayed by
  // dragging the slider back by hand. At the end, play means from the start.
  // Within an hour counts as the end: the slider's max is the passage
  // length rounded to a whole hour, so dragging it fully right can leave the
  // clock a fraction short of the true end.
  if (S.clock >= S.totalHours - 1) {
    S.clock = 0;
    syncClockUI();
  }
  S.playing = true;
  document.querySelector('.ic-play').hidden = true;
  document.querySelector('.ic-pause').hidden = false;
  lastFrame = performance.now();
  const step = (now) => {
    if (!S.playing) return;
    // A backgrounded tab pauses rAF. On return `now - lastFrame` can be
    // minutes, which would jump the hull across the passage in one frame, so
    // cap a step at a plausible frame time.
    const dt = Math.min((now - lastFrame) / 1000, 0.1);
    lastFrame = now;
    // Whole passage in roughly twenty seconds, whatever its length.
    S.clock += dt * (S.totalHours / 20);
    if (S.clock >= S.totalHours) { S.clock = S.totalHours; stopPlay(); }

    // Monitoring, not a one-off check at planning time. The hull moving
    // forward is what brings a hazard into range, so the gate is re-evaluated
    // every frame and the passage stops itself the moment one is raised.
    monitor();

    syncClockUI();
    syncFieldToClock();
    draw();
    if (S.playing) rafId = requestAnimationFrame(step);
  };
  rafId = requestAnimationFrame(step);
}

function stopPlay() {
  S.playing = false;
  if (S.voyageWaiting) { S.voyageWaiting = false; renderFieldTags(); }
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;
  const play = document.querySelector('.ic-play');
  const pause = document.querySelector('.ic-pause');
  if (play) play.hidden = false;
  if (pause) pause.hidden = true;
}

/* ------------------------------------------------------------------ UI */
function setView(v) {
  S.view = v;
  S.frame = null;
  for (const b of document.querySelectorAll('.seg__b')) {
    b.classList.toggle('is-on', b.dataset.view === v);
  }
  draw();
}

function syncHazardLegend() {
  const row = document.getElementById('hazLegRow');
  if (row) row.hidden = !S.layers.hazard;
}

function buildLayers() {
  const host = document.getElementById('layerList');
  // The sea-ice field and the iceberg probability field are always drawn:
  // every route on the chart is planned on them.
  const defs = [
    ['rings', 'Credible radii', '#c88cff'],
    ['bergs', 'Other tracked bergs', 'var(--dim)'],
    ['route', 'Corridors', 'var(--cyan)'],
    ['graticule', 'Graticule', 'var(--ghost)'],
  ];
  host.innerHTML = '';
  for (const [key, label, colour] of defs) {
    const row = el('label', { class: 'layer' });
    row.innerHTML = `<input type="checkbox" ${S.layers[key] ? 'checked' : ''}>`
      + `<span class="sw" style="background:${colour}"></span><span>${label}</span>`;
    row.querySelector('input').addEventListener('change', (e) => {
      S.layers[key] = e.currentTarget.checked;
      draw();
    });
    host.appendChild(row);
  }
}

/** The origin and destination are marked on the chart; redraw it. */
function paintWaypoints() {
  draw();
}

function chartToLonLat(ev) {
  const rect = ev.currentTarget.getBoundingClientRect();
  const { x, y } = map.unproject(ev.clientX - rect.left, ev.clientY - rect.top);
  return xyToLonLat(x, y);
}

function wireEvents() {
  const canvas = document.getElementById('chart');

  canvas.addEventListener('click', (ev) => {
    const { lon, lat } = chartToLonLat(ev);
    if (!Number.isFinite(lon) || lat > -40) return;
    if (S.arm === 'origin') {
      S.origin = { lon, lat }; S.from = null; S.arm = 'destination';
      document.getElementById('fromSel').value = '';
      document.getElementById('fromNote').textContent = 'Custom position from the chart.';
    } else {
      S.destination = { lon, lat }; S.to = null; S.arm = 'origin';
      document.getElementById('toSel').value = '';
      document.getElementById('toNote').textContent = 'Custom position from the chart.';
    }
    paintWaypoints(); invalidate(); refreshPlan();
  });

  canvas.addEventListener('mousemove', (ev) => {
    const { lon, lat } = chartToLonLat(ev);
    const out = document.getElementById('cursorReadout');
    if (!Number.isFinite(lon) || lat > -40) {
      out.textContent = 'outside the domain'; return;
    }
    let txt = `${Math.abs(lat).toFixed(2)}S  ${Math.abs(lon).toFixed(2)}${lon < 0 ? 'W' : 'E'}`;
    const v = S.selected ? vesselAt(S.clock) : null;
    if (v) {
      const rng = haversineKm(v.lon, v.lat, lon, lat);
      const dy = lat - v.lat;
      const dx = (lon - v.lon) * Math.cos(lat * Math.PI / 180);
      const brg = (Math.atan2(dx, dy) * 180 / Math.PI + 360) % 360;
      txt += `  ·  ${fmt(rng, 0)} km at ${brg.toFixed(0).padStart(3, '0')}deg`;
    }
    out.textContent = txt;
  });
  canvas.addEventListener('mouseleave', () => {
    document.getElementById('cursorReadout').textContent = 'move over the chart';
  });

  document.getElementById('vesselSel')
    .addEventListener('change', (e) => selectVessel(e.currentTarget.value));
  document.getElementById('fromSel')
    .addEventListener('change', (e) => selectPlace('from', e.currentTarget.value));
  document.getElementById('toSel')
    .addEventListener('change', (e) => selectPlace('to', e.currentTarget.value));

  document.getElementById('addToggle').addEventListener('click', () => {
    const f = document.getElementById('addForm'); f.hidden = !f.hidden;
  });
  document.getElementById('addCancel').addEventListener('click', () => {
    document.getElementById('addForm').hidden = true;
    document.getElementById('addErr').hidden = true;
  });
  document.getElementById('addForm').addEventListener('submit', submitVessel);
  document.getElementById('delVessel').addEventListener('click', removeVessel);

  document.getElementById('depDate').addEventListener('change', async (e) => {
    const inp = e.currentTarget;
    // `min` and `max` on a date input do not stop a date being TYPED, and the
    // engine refuses departures outside the data (planning on another day's
    // ice would put the wrong season under the route). Clamp here, and say
    // so, rather than let the navigator find out from a refusal at Plan.
    let v = inp.value;
    if (!v) { inp.value = S.depDate; return; }
    if ((inp.min && v < inp.min) || (inp.max && v > inp.max)) {
      const clamped = inp.min && v < inp.min ? inp.min : inp.max;
      toast('No ice data for that date',
        `The analysis covers ${fmtDate(inp.min)} to ${fmtDate(inp.max)}. `
        + `Showing ${fmtDate(clamped)} instead.`);
      v = clamped;
      inp.value = v;
    }
    S.depDate = v;
    fieldCache.clear(); S.hazard = null;
    invalidate();
    busy(true, 'Loading field'); await loadField(0); busy(false);
    draw();
  });

  const tol = document.getElementById('tolRange');
  tol.addEventListener('input', (e) => {
    S.tolerance = +e.currentTarget.value / 100;
    document.getElementById('tolVal').textContent = S.tolerance.toFixed(2);
  });
  tol.addEventListener('change', () => { if (S.options.length) planPassage(); });
  document.getElementById('postChk').addEventListener('change', (e) => {
    S.usePosterior = e.currentTarget.checked;
    if (S.options.length) planPassage();
  });

  document.getElementById('planBtn').addEventListener('click', planPassage);
  document.getElementById('wiRun')?.addEventListener('click', runWhatIf);
  document.getElementById('clearBtn').addEventListener('click', () => {
    S.origin = S.destination = S.from = S.to = null; S.arm = 'origin';
    document.getElementById('fromSel').value = '';
    document.getElementById('toSel').value = '';
    document.getElementById('fromNote').textContent = '';
    document.getElementById('toNote').textContent = '';
    paintWaypoints(); invalidate(); refreshPlan();
  });

  for (const b of document.querySelectorAll('.seg__b')) {
    b.addEventListener('click', () => {
      if (b.dataset.view === 'radar' && !S.selected) return;
      setView(b.dataset.view);
    });
  }

  const range = document.getElementById('clockRange');
  range.addEventListener('input', (e) => {
    stopPlay();
    S.clock = +e.currentTarget.value;
    // Scrubbing moves the hull too, so the same monitoring applies: a hazard
    // must not be reachable by dragging past it.
    monitor();
    syncClockUI(); draw();
  });
  range.addEventListener('change', () => { syncFieldToClock().then(draw); });
  document.getElementById('playBtn').addEventListener('click',
    () => (S.playing ? stopPlay() : startPlay()));

  const drawer = document.getElementById('diagDrawer');
  const legend = document.getElementById('legendPanel');
  document.getElementById('legendBtn').addEventListener('click', () => {
    legend.hidden = !legend.hidden;
  });
  document.getElementById('legendClose').addEventListener('click', () => {
    legend.hidden = true;
  });

  document.getElementById('diagBtn').addEventListener('click',
    () => { drawer.hidden = false; });
  document.getElementById('diagClose').addEventListener('click',
    () => { drawer.hidden = true; });
  drawer.addEventListener('click', (e) => {
    if (e.target === drawer) drawer.hidden = true;
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') drawer.hidden = true;
    if (e.key === ' ' && S.totalHours && e.target === document.body) {
      e.preventDefault(); S.playing ? stopPlay() : startPlay();
    }
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stopPlay();
  });
  window.addEventListener('resize', () => draw(), { passive: true });
  refreshPlan(); paintWaypoints();
}

/* -------------------------------------------------------------- the tour
   What SIH Guide Tour Mode (tour.js) drives: the console's own play, view
   and state, never a copy of them. It does nothing a navigator could not do
   by hand, and it puts the navigator's setup back when it ends. */
let _ready;
const consoleReady = new Promise((r) => { _ready = r; });

export const tour = {
  /** Resolves once the console has loaded its places, hulls and events. */
  ready: consoleReady,

  /** The setup on screen, to put back after the tour. */
  snapshot() {
    const val = (id) => document.getElementById(id)?.value ?? '';
    const html = (id) => document.getElementById(id)?.innerHTML ?? '';
    return {
      ship: S.vessel?.ship_id || '', from: val('fromSel'), to: val('toSel'),
      origin: S.origin, destination: S.destination, placeFrom: S.from, placeTo: S.to,
      fromNote: html('fromNote'), toNote: html('toNote'), arm: S.arm,
      depDate: S.depDate, tolerance: S.tolerance, usePosterior: S.usePosterior,
    };
  },

  /** Put a snapshot back: the same hull, places, day and settings, and no
      passage planned. */
  async restore(snap) {
    if (!snap) return;
    stopPlay();
    S.frame = null;
    if (S.view !== 'chart') setView('chart');
    const sel = document.getElementById('vesselSel');
    if (snap.ship && S.vessels.some((v) => v.ship_id === snap.ship)) {
      sel.value = snap.ship;
      selectVessel(snap.ship);
    }
    document.getElementById('fromSel').value = snap.from;
    document.getElementById('toSel').value = snap.to;
    S.from = snap.placeFrom; S.to = snap.placeTo;
    S.origin = snap.origin; S.destination = snap.destination; S.arm = snap.arm;
    document.getElementById('fromNote').innerHTML = snap.fromNote;
    document.getElementById('toNote').innerHTML = snap.toNote;
    S.tolerance = snap.tolerance;
    document.getElementById('tolRange').value = String(Math.round(snap.tolerance * 100));
    document.getElementById('tolVal').textContent = snap.tolerance.toFixed(2);
    S.usePosterior = snap.usePosterior;
    document.getElementById('postChk').checked = snap.usePosterior;
    if (snap.depDate && snap.depDate !== S.depDate) {
      S.depDate = snap.depDate;
      document.getElementById('depDate').value = snap.depDate;
      fieldCache.clear();
    }
    S.hazard = null; S.bergs = [];
    invalidate();
    refreshPlan();
    await loadField(0);                 // the departure-day ice, not a lead
    draw();
  },

  play() { if (!S.playing) startPlay(); },
  pause() { stopPlay(); },
  radar() { if (S.selected) setView('radar'); },
  chart() { setView('chart'); },
  /** Frame the chart on a point, `km` either side of it. */
  frame(lon, lat, km) {
    if (Number.isFinite(lon) && Number.isFinite(lat)) { S.frame = { lon, lat, km }; draw(); }
  },

  state() {
    const trig = S.voyage?.pending_proposal?.trigger?.[0] || null;
    return {
      clock: S.clock, total: S.totalHours, playing: S.playing,
      arrived: S.totalHours > 0 && S.clock >= S.totalHours - 1e-6,
      blocked: passageBlocked(),
      rerouted: S.options.some((o) => o.rerouted),
      trigger: trig && { kind: trig.kind, ref: trig.ref, lat: trig.lat, lon: trig.lon },
    };
  },
};

main();
