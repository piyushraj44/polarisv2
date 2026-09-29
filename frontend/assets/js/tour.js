/* SIH Guide Tour Mode: the console demonstrating itself, for a presenter.

   It plans one real passage, Rothera to Port Louis for the PC5 resupply
   vessel leaving on 13 December 2023, on the archived forecast for that day,
   and runs it through the console the way a navigator would: it sets the
   controls, plans the passage, sails it, takes the diversion the voyage
   monitor proposes when a berg's forecast drift crosses the route, and plays
   the rest on radar to arrival. Five steps, each moving on by itself.

   Its captions name what was selected and what each panel shows, and quote
   no computed result: every ETA, saving and check is on the screen they
   point at, so they cannot disagree with it. When the tour ends the
   navigator's own setup is put back. */

import { tour as api } from './console.js?v=e7b34e10';

const DEMO = { vessel: 'POLARIS-DEMO-1', from: 'STN-ROT', to: 'PORT-PLU', date: '2023-12-13' };
const DWELL_MS = 8000;                 // reading time before a step moves on

const $ = (sel) => document.querySelector(sel);
const visible = (el) => !!el && !el.hidden && el.getClientRects().length > 0;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let state = null;
let tokens = 0;                  // across tours, so a leftover step never matches

/** Whether the step that started with `token` is still the one running. */
const live = (token) => !!state && state.token === token;

async function waitFor(test, ms, token) {
  const t0 = performance.now();
  while (performance.now() - t0 < ms) {
    if (!live(token)) return null;
    const v = test();
    if (v) return v;
    await sleep(200);
  }
  return null;
}

function setField(sel, value) {
  const el = $(sel);
  if (!el) return false;
  if (el.tagName === 'SELECT' && ![...el.options].some((o) => o.value === value)) return false;
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  return true;
}

const optionText = (sel) => $(sel)?.selectedOptions?.[0]?.textContent?.trim() || '';

function dayText(iso) {
  const d = new Date(`${iso}T00:00:00Z`);
  return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric',
    timeZone: 'UTC' });
}

/* ------------------------------------------------------------ the steps */
async function setupAndPlan(token) {
  const ready = await waitFor(() => $('#vesselSel')?.options.length
    && $('#fromSel')?.options.length > 1, 20000, token);
  if (!live(token)) return;
  if (!ready) throw new Error('The console has no vessels or places: is the API running?');
  const ok = setField('#vesselSel', DEMO.vessel) && setField('#fromSel', DEMO.from)
    && setField('#toSel', DEMO.to) && setField('#depDate', DEMO.date);
  if (!ok) throw new Error('The demonstration vessel or places are not in this console.');
  state.selected = [
    ['Vessel', optionText('#vesselSel')],
    ['From', optionText('#fromSel')],
    ['To', optionText('#toSel')],
    ['Departure', dayText($('#depDate').value)],
  ];
  paint(true);
  if (!await waitFor(() => !$('#planBtn')?.disabled, 15000, token)) {
    if (live(token)) throw new Error('The passage could not be planned.');
    return;
  }
  $('#planBtn').click();
  const got = await waitFor(() => document.querySelector('#routeOpts .opt'), 120000, token);
  if (live(token) && !got) throw new Error('No routes came back in time.');
}

async function diversion(token) {
  api.chart();
  api.play();
  const btn = await waitFor(() => $('#gateDivert'), 180000, token);
  if (!live(token)) return;
  if (!btn) throw new Error('The voyage monitor raised no diversion on this passage.');
  const where = api.state().trigger;         // the finding the diversion answers
  await sleep(3500);                         // the alert, readable before it is taken
  if (!live(token)) return;
  $('#gateDivert')?.click();
  const done = await waitFor(() => api.state().rerouted, 90000, token);
  if (!live(token)) return;
  if (!done) throw new Error('The diversion did not come back in time.');
  api.pause();
  // Frame the stretch the diversion changed: the old line and the new one
  // around the berg, which at full-chart scale are a few pixels apart.
  if (where) api.frame(where.lon, where.lat, 650);
}

async function radarToArrival(token) {
  api.radar();
  api.play();
  const done = await waitFor(() => {
    // A later proposal on the way is taken too: the tour always sails the
    // route the monitor plans around the hazard.
    const go = $('#gateDivert');
    const now = api.state();
    if (go && !go.dataset.tourTaken) {
      go.dataset.tourTaken = '1';          // one press per proposal
      go.click();
    } else if (!go && !now.playing && !now.arrived && !now.blocked
               && now.clock < now.total - 1) {
      api.play();
    }
    return now.arrived;
  }, 300000, token);
  if (live(token) && !done) throw new Error('The passage did not reach its destination in time.');
}

const STEPS = [
  { title: 'Route setup', target: '.rail--l', run: setupAndPlan, list: true,
    text: 'The system has selected the vessel type, the departure point, the '
      + 'destination and the date. This is the route and vessel configuration '
      + 'being planned.' },
  { title: 'Real-time iceberg diversion', target: '.stage__canvas', place: 'inside',
    run: diversion,
    text: 'The voyage monitor re-checks the route ahead every 6 hours, on a forecast '
      + 're-issued each day. When a berg’s forecast drift crosses the route inside '
      + 'its safety zone, it raises the alert with the berg’s CPA and TCPA and plans '
      + 'the safest route around it from the ship’s position. Approved here, the new '
      + 'route replaces the old line.' },
  { title: 'Radar mode', target: '#routeOpts', place: 'rail', mask: false,
    run: radarToArrival, dwell: 3000,
    text: 'Radar follows the ship to arrival on the approved route. On the right are '
      + 'the three route choices: Safest weighs risk most, Balanced spreads the '
      + 'weight across risk, fuel and time, Fastest weighs time most. Safest now '
      + 'carries the diversion.' },
  { title: 'Route comparison', target: '#routeOpts', place: 'rail',
    text: 'Each card shows only what tells the routes apart: ETA, fuel saved and CO₂ '
      + 'saved against a conventional route planned on the seasonal average, a risk '
      + 'badge and, where there is one, a status line. Nothing is repeated across '
      + 'the cards.' },
  { title: 'Route assessment', target: '#assessPane', place: 'rail', final: true,
    text: 'The selected route, assessed once: the way back to open sea, the chance of '
      + 'ice above the hull’s limit and the berg stress test, each at the time the '
      + 'ship reaches each leg, beside its IMO Polar Code rating.' },
];

/* ------------------------------------------------------------ the frame */
function frame() {
  const root = document.createElement('div');
  root.className = 'tour';
  root.innerHTML = '<div class="tour__ring" aria-hidden="true"></div>'
    + '<div class="tour__card" role="dialog" aria-modal="false" aria-labelledby="tourTitle">'
    + '<div class="tour__k mono"></div><h3 id="tourTitle" class="tour__t"></h3>'
    + '<dl class="tour__list mono" hidden></dl>'
    + '<p class="tour__p"></p><p class="tour__err" hidden></p>'
    + '<div class="tour__bar" aria-hidden="true"><i></i></div>'
    + '<div class="tour__acts">'
    + '<button class="btn btn--sm btn--ghost" type="button" data-act="end">End tour</button>'
    + '<button class="btn btn--sm btn--primary" type="button" data-act="next">Next</button></div></div>';
  document.body.appendChild(root);
  root.querySelector('[data-act="end"]').addEventListener('click', end);
  root.querySelector('[data-act="next"]').addEventListener('click', next);
  return root;
}

function place(scroll = false) {
  if (!state) return;
  const step = STEPS[state.i];
  const ring = state.root.querySelector('.tour__ring');
  const card = state.root.querySelector('.tour__card');
  const el = step.target ? $(step.target) : null;
  const vw = window.innerWidth, vh = window.innerHeight;
  let cw = Math.min(360, vw - 32);
  ring.classList.toggle('tour__ring--clear', step.mask === false);
  if (!visible(el)) {
    ring.hidden = true;
    card.style.width = `${cw}px`;
    card.style.left = `${(vw - cw) / 2}px`;
    card.style.top = `${Math.max(16, vh / 2 - card.offsetHeight / 2)}px`;
    return;
  }
  if (scroll) el.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  const r = el.getBoundingClientRect();
  ring.hidden = false;
  Object.assign(ring.style, { left: `${r.left - 6}px`, top: `${r.top - 6}px`,
    width: `${r.width + 12}px`, height: `${r.height + 12}px` });

  if (vw < 760) {
    // One column: a sheet along the foot of the screen.
    card.style.width = `${vw - 24}px`;
    card.style.left = '12px';
    card.style.top = `${Math.max(12, vh - card.offsetHeight - 12)}px`;
    return;
  }
  const rail = $('.rail--r')?.getBoundingClientRect();
  if (step.place === 'rail' && rail && rail.width < vw * 0.6) {
    // Within the results rail, clear of the chart: below the target if it
    // fits, else above it, else at the foot of the rail.
    cw = Math.min(360, rail.width - 16);
    card.style.width = `${cw}px`;
    const h = card.offsetHeight;
    let top = r.bottom + 14;
    if (top + h > vh - 12) top = r.top - h - 14;
    if (top < 12) top = vh - h - 12;
    card.style.left = `${rail.left + (rail.width - cw) / 2}px`;
    card.style.top = `${Math.max(12, top)}px`;
    return;
  }
  card.style.width = `${cw}px`;
  const h = card.offsetHeight;
  if (step.place === 'inside') {
    // In the lower left of the chart, where the alert and the new route are not.
    card.style.left = `${r.left + 16}px`;
    card.style.top = `${Math.max(16, r.bottom - h - 64)}px`;
    return;
  }
  let left = r.right + 16;
  if (left + cw > vw - 16) left = r.left - cw - 16;
  if (left < 16) left = Math.min(Math.max(16, r.left), vw - cw - 16);
  let top = left === r.right + 16 || left === r.left - cw - 16
    ? r.top : r.bottom + 16;
  if (top + h > vh - 16) top = Math.max(16, vh - h - 16);
  card.style.left = `${left}px`;
  card.style.top = `${Math.max(16, top)}px`;
}

function paint(busy = false, error = '') {
  const step = STEPS[state.i];
  const q = (s) => state.root.querySelector(s);
  q('.tour__k').textContent = `SIH Guide Tour Mode · Step ${state.i + 1} of ${STEPS.length}`;
  q('.tour__t').textContent = step.title;
  const list = q('.tour__list');
  const rows = step.list && state.selected.length ? state.selected : null;
  list.hidden = !rows;
  list.innerHTML = rows ? rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('') : '';
  q('.tour__p').textContent = step.text;
  const err = q('.tour__err');
  err.hidden = !error;
  err.textContent = error ? `${error} You can carry on by hand, or end the tour.` : '';
  const nx = q('[data-act="next"]');
  nx.disabled = busy;
  nx.textContent = step.final ? 'Finish' : 'Next';
  q('.tour__bar').classList.toggle('is-busy', busy);
  place(true);
}

/** Show the reading time running down, then move on. */
function dwell(ms, token) {
  const bar = state.root.querySelector('.tour__bar i');
  bar.style.transition = 'none';
  bar.style.width = '0%';
  void bar.offsetWidth;
  bar.style.transition = `width ${ms}ms linear`;
  bar.style.width = '100%';
  state.timer = setTimeout(() => { if (live(token)) go(state.i + 1); }, ms);
}

async function go(i) {
  if (!state || i < 0 || i >= STEPS.length) return;
  clearTimeout(state.timer);
  state.i = i;
  const token = state.token = ++tokens;
  const step = STEPS[i];
  paint(!!step.run);
  if (step.run) {
    try {
      await step.run(token);
    } catch (e) {
      if (live(token)) paint(false, e.message);
      return;
    }
    if (!live(token)) return;
    paint(false);
  }
  if (!step.final) dwell(step.dwell ?? DWELL_MS, token);
}

function next() {
  if (!state) return;
  if (state.i === STEPS.length - 1) { end(); return; }
  go(state.i + 1);
}

function onMove() { place(false); }

function onKey(e) {
  if (state && e.key === 'Escape') end();
}

export async function start() {
  if (state) return;
  state = { i: 0, token: 0, timer: null, selected: [], setup: null, root: frame() };
  window.addEventListener('resize', onMove);
  window.addEventListener('scroll', onMove, true);
  document.addEventListener('keydown', onKey);
  const card = state.root.querySelector('.tour__card');
  card.tabIndex = -1;
  card.focus();
  paint(true);
  // The navigator's setup is only there once the console has loaded it.
  await api.ready;
  if (!state) return;
  state.setup = api.snapshot();
  go(0);
}

export function end() {
  if (!state) return;
  const setup = state.setup;
  clearTimeout(state.timer);
  state.root.remove();
  state = null;
  window.removeEventListener('resize', onMove);
  window.removeEventListener('scroll', onMove, true);
  document.removeEventListener('keydown', onKey);
  // The tour's passage goes; the navigator's own setup comes back.
  if (setup) api.restore(setup);
  $('#tourBtn')?.focus();
}

$('#tourBtn')?.addEventListener('click', start);
if (new URLSearchParams(location.search).has('tour')) start();
