/* ============================================================================
   POLARIS: landing page orchestration

   Every number rendered here comes from data/presentation.json?v=e7b34e10, which is
   generated from the trained artifacts by scripts/export_presentation.py.
   Nothing is hardcoded in this file; if a metric is missing the UI shows a
   dash rather than inventing one.

   Two sections animate, each playing real data rather than decoration:
   the seven-day sea-ice forecast beside what was then observed, and one
   iceberg's seven-day forecast with its uncertainty circles growing. Each
   starts when it scrolls into view, can be paused and stepped by hand, and
   stays still for anyone who has asked their system for reduced motion.
   ========================================================================= */

import {
  loadSnapshot, loadGeoJSON, initReveal, initCounters, onScroll,
  scrollProgress, clamp, fmt, fmtCompact, fmtDate, isMobile,
  prefersReducedMotion, initThemeToggle, onThemeChange, cssVar, haversineKm,
} from './lib.js?v=e7b34e10';
import { AntarcticGlobe, webglAvailable } from './globe.js?v=e7b34e10';
import { PolarMap, ANTARCTIC_BOUNDS, boundsAround } from './maps.js?v=e7b34e10';
import {
  lineChart, extentChart, iceLegend,
} from './charts.js?v=e7b34e10';

// A presentation must always open on the hero, never wherever the viewer
// happened to be before a reload.
if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
if (!window.location.hash) window.scrollTo(0, 0);

const boot = document.getElementById('boot');
const bootBar = document.getElementById('bootBar');
const bootMsg = document.getElementById('bootMsg');

function progress(pct, msg) {
  if (bootBar) bootBar.style.width = `${pct}%`;
  if (msg && bootMsg) bootMsg.textContent = msg;
}

function finishBoot() {
  progress(100, 'Ready');
  setTimeout(() => boot?.classList.add('is-done'), 320);
}

const PROFILE_NAME = { SAFETY_FIRST: 'Safety first', BALANCED: 'Balanced',
                       SPEED_FIRST: 'Speed first' };

/* ========================================================================== */
async function main() {
  progress(8, 'Loading model outputs');

  let D;
  try {
    D = await loadSnapshot();
  } catch {
    bootMsg.textContent = 'Data snapshot missing';
    bootMsg.style.color = 'var(--alert)';
    setTimeout(() => boot.classList.add('is-done'), 1400);
    showSnapshotError();
    return;
  }

  progress(30, 'Reading coastlines');
  const land = await loadGeoJSON('ne110_land');

  progress(48, 'Rendering fields');
  renderHud(D);
  renderFooter(D);
  renderBrief(D);
  renderFuel(D);
  renderMetrics(D);
  renderCharts(D);
  initFinaleLayers();
  renderForecast(D);
  renderTrajectory(D);
  renderCase(D);
  initVideo();

  progress(70, 'Building globe');
  await initGlobe(D, land);

  progress(88, 'Wiring sections');
  initScenes(D);
  initNav();
  initThemeToggle();
  initReveal();
  initCounters();

  finishBoot();
}

/* ------------------------------------------------------------------ HUD --- */
function renderHud(D) {
  const s = D.store || {};
  setText('hudDays', fmt(s.n_days));
  setText('hudBergs', fmt(D.icebergs?.n_icebergs_total));
  setText('hudFixes', fmt(D.icebergs?.n_fixes_total));
  const src = document.getElementById('hudSource');
  if (src) {
    const real = s.sic_source === 'observed';
    src.textContent = real
      ? 'observed satellite data'
      : `SYNTHETIC data: ${s.sic_source}`;
    if (!real) src.style.color = 'var(--warn)';
  }
  const lg = document.getElementById('heroIceLegend');
  if (lg) {
    iceLegend(lg, { width: 190 });
    onThemeChange(() => iceLegend(lg, { width: 190 }));
  }
}

function renderFooter(D) {
  const a = D.artifacts || {};
  const v = [
    a.seaice_convlstm?.version && `seaice ${a.seaice_convlstm.version}`,
    a.drift_hybrid?.version && `drift ${a.drift_hybrid.version}`,
  ].filter(Boolean).join(' · ');
  setText('footVersions', v || '-');
}

/* ------------------------------------------------------ 01 the brief --- */
/* One headline number for each part of the problem statement, each the same
   figure the section it links to shows in full. */
function renderBrief(D) {
  const o = D.seaice_evaluation?.overall || {};
  setText('bfIceClim', o.model?.rmse && o.climatology?.rmse
    ? `${((1 - o.model.rmse / o.climatology.rmse) * 100).toFixed(0)}%` : '-');
  const mob = D.artifacts?.drift_hybrid?.metrics?.mobile_only || {};
  setText('bfDriftGain', mob.fde_improvement_vs_persistence_pct != null
    ? `${mob.fde_improvement_vs_persistence_pct.toFixed(0)}%` : '-');
  const cov = (D.calibration?.conformal_coverage || []).find((r) =>
    r.regime === 'mobile' && Math.abs(r.nominal - 0.9) < 1e-6);
  setText('bfCover', cov ? `${(cov.empirical_conformal * 100).toFixed(0)}%` : '-');
  const fs = D.fuel_study || {};
  const mod = (fs.by_severity || []).find((r) => r.severity === 'moderate pack');
  setText('bfFuel', mod ? `${mod.saved_pct_median.toFixed(1)}%` : '-');
  setText('bfSafe', fs.polaris_over_class_limit != null
    ? `${fs.polaris_over_class_limit} of ${fmt(fs.n_routable)}` : '-');
}

/* ------------------------------------------------------ fuel, routes --- */
/* The fuel study (scripts/fuel_study.py): median saving per leg against a
   conventionally planned passage, by how much ice that passage met. */
function renderFuel(D) {
  const fs = D.fuel_study;
  const rows = fs?.by_severity || [];
  if (!rows.length) return;
  const host = document.getElementById('fuelChart');
  const max = Math.max(...rows.map((r) => r.saved_pct_median), 1);
  const cap = (t) => t.charAt(0).toUpperCase() + t.slice(1);
  if (host) {
    host.innerHTML = `<div class="fbars">${rows.map((r) => `
      <div class="fbar">
        <span class="fbar__k">${cap(r.severity)}<em>${fmt(r.n_legs)} legs · mean ice
          ${Math.round(r.mean_clim_sic * 100)}%</em></span>
        <span class="fbar__track"><i style="--w:${((r.saved_pct_median / max) * 100).toFixed(1)}%"></i></span>
        <span class="fbar__v">${r.saved_pct_median.toFixed(1)}%<em>best leg
          ${r.saved_pct_max.toFixed(1)}%</em></span>
      </div>`).join('')}</div>`;
  }
  const mod = rows.find((r) => r.severity === 'moderate pack');
  const open = rows.find((r) => r.severity === 'open water');
  setHTML('fuelModerate', mod ? `${mod.saved_pct_median.toFixed(1)}<span class="u">%</span>` : '-');
  setText('fuelModerateN', mod ? fmt(mod.n_legs) : '-');
  setText('fuelSafe', fs.polaris_over_class_limit != null ? String(fs.polaris_over_class_limit) : '-');
  setText('fuelRoutable', fmt(fs.n_routable));
  setText('fuelConv', fs.conventional_over_class_limit != null
    ? String(fs.conventional_over_class_limit) : '-');
  setText('fuelOpen', open ? `${open.saved_pct_median.toFixed(1)}%` : '-');
  setText('fuelOpenN', open ? fmt(open.n_legs) : '-');
}

/* ------------------------------------------ 05 metrics on held-out data --- */
function renderMetrics(D) {
  const se = D.seaice_evaluation || {};
  const sm = D.artifacts?.seaice_convlstm?.metrics || {};
  const dm = D.artifacts?.drift_hybrid?.metrics || {};
  const mob = dm.mobile_only || {};

  // ---- what the scores were measured on
  setText('vSeaiceWindows2', fmt(se.n_test_windows ?? sm.n_test_windows));
  setText('vDriftWindows2', fmt(dm.n_test_windows));
  setText('vDriftMobile', fmt(mob.n_windows));

  // ---- the calibrated chance of ice above the hull's limit, on the test half
  const ir = D.ice_risk || {};
  setText('lsGap', ir.worst_gap != null ? String(Math.round(ir.worst_gap * 100)) : '-');

  // ---- the decision-layer backtest (scripts.backtest_decisions)
  renderBacktest(D.decision_backtest);

  // ---- 10 datasets: the iceberg record's real size
  setText('dsBergs', fmt(D.icebergs?.n_icebergs_total));
  setText('dsFixes', fmt(D.icebergs?.n_fixes_total));
}

/* The voyage monitor's alerts, replayed over the test half-year and scored
   against the observed ice and berg tracks. Every figure is the export's. */
function renderBacktest(bt) {
  const host = document.getElementById('btBlock');
  const s = bt?.summary;
  if (!host || !s) return;
  const ice = s.by_kind?.ICE || {};
  const berg = s.by_kind?.BERG || {};
  const esc = s.by_kind?.ESCAPE || {};
  const h = (v) => (v == null ? '-' : `${Math.round(v)} hours`);
  const allOr = (k) => (k.detected === k.hazards ? `all ${fmt(k.hazards)}` : fmt(k.detected));
  const text = `Replayed at its 6-hour checks over ${fmt(s.sailed)} passages that sailed `
    + `in July to December 2023, with the route held fixed: ice above the hull's `
    + `limit was met on ${fmt(ice.hazards)} passages and alerted before it on `
    + `${allOr(ice)}, a median ${h(ice.median_lead_hours)} ahead. Of ${fmt(berg.hazards)} `
    + `bergs that came within the standoff, ${allOr(berg)} were alerted first; `
    + `${fmt(berg.false_alarms)} berg alerts were for bergs that stayed outside it, which `
    + `is what a safety zone that includes the forecast's uncertainty is for. The way `
    + `back to open sea was lost on ${fmt(esc.hazards)} passages, alerted before it on `
    + `${allOr(esc)}. ${fmt(s.refused)} more passages were refused at planning: no legal `
    + `corridor.`;
  document.getElementById('btText').textContent = text;
  host.hidden = false;
  // The brief's fourth card: every kind of hazard, and every alert that had none.
  const kinds = [ice, berg, esc];
  const hit = kinds.reduce((a, k) => a + (k.detected || 0), 0);
  const all = kinds.reduce((a, k) => a + (k.hazards || 0), 0);
  setText('bfAlerted', `${fmt(hit)} of ${fmt(all)}`);
  setText('bfFalse', fmt(kinds.reduce((a, k) => a + (k.false_alarms || 0), 0)));
}

/* --------------------------------------------------------------- charts --- */
function renderCharts(D) {
  const se = D.seaice_evaluation || {};
  const perLead = se.per_lead || {};

  // ---- sea-ice RMSE by lead day
  const host = document.getElementById('seaiceChart');
  if (host && perLead.model) {
    const mk = (key, name, color, dash) => ({
      name, color, dash,
      values: (perLead[key] || []).map((r) => ({ x: r.lead_day, y: r.rmse })),
    });
    lineChart(host, {
      series: [
        mk('model', 'POLARIS ConvLSTM', 'var(--blue)'),
        mk('persistence', 'Persistence', 'var(--ice)', '4 3'),
        mk('damped_persistence', 'Damped persistence', 'var(--caution)', '2 3'),
      ],
      xLabel: 'Forecast lead day', yLabel: 'RMSE',
      formatY: (v) => v.toFixed(3),
      formatX: (v) => `+${v}`,
      yMax: 0.11, height: 330,
    });
  }

  // ---- drift error growth
  const driftHost = document.getElementById('driftChart');
  const dm = D.artifacts?.drift_hybrid?.metrics?.per_lead_mean_km;
  if (driftHost && dm) {
    const mk = (key, name, color, dash) => ({
      name, color, dash,
      values: (dm[key] || []).map((v, i) => ({ x: i + 1, y: v })),
    });
    lineChart(driftHost, {
      series: [
        mk('hybrid', 'Hybrid (physics + GBM)', 'var(--cyan)'),
        mk('persistence', 'Persistence', 'var(--ice)', '4 3'),
        mk('physics', 'Physics only', 'var(--warn)', '2 3'),
      ],
      xLabel: 'Forecast lead day', yLabel: 'Mean error km',
      formatY: (v) => v.toFixed(0),
      formatX: (v) => `+${v}`,
      height: 330,
    });
  }

  // ---- the chronological split, drawn on the observed extent record
  const extHost = document.getElementById('extentChart');
  if (extHost && D.extent_series?.length) {
    // Thin to roughly every third day: 1095 points is more than the pixels.
    const data = D.extent_series.filter((_, i) => i % 3 === 0);
    const annos = [];
    for (const [yr, lbl] of [['2023', '2023 record low']]) {
      const inYear = D.extent_series.filter((r) => r.date.startsWith(yr));
      if (!inYear.length) continue;
      const min = inYear.reduce((a, b) => (b.extent_km2 < a.extent_km2 ? b : a));
      const nearest = data.reduce((a, b) =>
        Math.abs(new Date(b.date) - new Date(min.date)) <
        Math.abs(new Date(a.date) - new Date(min.date)) ? b : a);
      annos.push({ date: nearest.date, label: lbl, color: 'var(--alert)' });
    }
    extentChart(extHost, {
      data, splits: D.store?.splits, annotations: annos,
      width: 1180, height: 240,
    });
  }
}

/* ---------------------------------------------------------------- video --- */
/** The walkthrough video, in the decision-support section. Its YouTube ID is
    the one setting on the page (data-youtube-id on #videoFrame); until it is
    set, the console screenshot stays in its place. */
function initVideo() {
  const frame = document.getElementById('videoFrame');
  const id = (frame?.dataset.youtubeId || '').trim();
  if (!frame || !/^[A-Za-z0-9_-]{6,20}$/.test(id)) return;
  const iframe = document.createElement('iframe');
  iframe.src = `https://www.youtube-nocookie.com/embed/${id}`;
  iframe.title = 'POLARIS walkthrough video';
  iframe.loading = 'lazy';
  iframe.allow = 'accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture';
  iframe.allowFullscreen = true;
  frame.replaceChildren(iframe);
  frame.classList.add('has-video');
}

/** The finale's Choose, Assess, Alert, Compare, Decide cascade. */
function initFinaleLayers() {
  const layers = document.getElementById('layers');
  const finale = document.getElementById('finale');
  if (!layers || !finale) return;
  const spans = [...layers.querySelectorAll('span')];
  onScroll(() => {
    const p = scrollProgress(finale, { start: 0.1, end: 0.7 });
    const active = clamp(Math.round(p * spans.length), 0, spans.length);
    spans.forEach((s, i) => s.classList.toggle('is-on', i < active));
  });
}

/* ------------------------------------------------------------ animation --- */
/** Call `fn` once, the first time `el` is well inside the viewport. */
function whenVisible(el, fn, threshold = 0.45) {
  if (!el) return;
  if (!('IntersectionObserver' in window)) { fn(); return; }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) {
      io.disconnect();
      fn();
    }
  }, { threshold });
  io.observe(el);
}

/** Watch whether `el` is on screen; animations pause while it is not. */
function trackVisibility(el, onChange, threshold = 0.2) {
  if (!el || !('IntersectionObserver' in window)) return;
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => onChange(e.isIntersecting));
  }, { threshold });
  io.observe(el);
}

function setPlayButton(btn, playing, idleLabel) {
  if (!btn) return;
  btn.classList.toggle('is-playing', playing);
  btn.setAttribute('aria-pressed', String(playing));
  const i = btn.querySelector('.play-btn__i');
  const l = btn.querySelector('.play-btn__l');
  if (i) i.innerHTML = playing ? '&#10074;&#10074;' : '&#9654;';
  if (l) l.textContent = playing ? 'Pause' : idleLabel;
}

/* ----------------------------------------------- 02 sea-ice forecast --- */
function renderForecast(D) {
  const fc = D.forecast_demo;
  if (!fc) return;

  setHTML('tlNote', `One forecast, issued ${fmtDate(fc.init_date)} in the
    held-out test period, shown beside what the satellites then observed.
    Pick a day, or press play to step through the week.`);

  // ---- timeline
  const track = document.getElementById('tlTrack');
  const obsCanvas = document.getElementById('obsCanvas');
  const predCanvas = document.getElementById('predCanvas');
  const playBtn = document.getElementById('tlPlay');
  if (!track || !obsCanvas || !predCanvas || !fc.leads?.length) return;

  const obsMap = new PolarMap(obsCanvas, { bounds: ANTARCTIC_BOUNDS, padding: 6 });
  const predMap = new PolarMap(predCanvas, { bounds: ANTARCTIC_BOUNDS, padding: 6 });
  const stride = fc.stride || 4;
  const landMask = D.hemisphere?.land_mask;
  const last = fc.leads.length;

  const cells = [
    { lead: 0, t: 'NOW', s: 'observed' },
    ...fc.leads.map((l) => ({ lead: l.lead_day, t: `T+${l.lead_day}d`, s: 'predicted' })),
  ];
  track.innerHTML = cells.map((c) => `
    <button class="tl-cell ${c.lead === 0 ? 'is-obs' : 'is-pred'}"
      data-lead="${c.lead}" type="button" aria-label="${c.lead === 0
        ? 'Initialisation day, observed' : `Lead day ${c.lead}, predicted`}">
      <span class="t">${c.t}</span><span class="s">${c.s}</span>
    </button>`).join('');

  let current = Math.min(4, last);
  let timer = null;

  function draw(lead) {
    const isNow = lead === 0;
    const L = isNow ? null : fc.leads[lead - 1];
    const truth = isNow ? fc.observed_at_init : L.observed;
    const pred = isNow ? fc.observed_at_init : L.predicted;
    const when = isNow ? fc.init_date : L.date;

    for (const [map, values] of [[obsMap, truth], [predMap, pred]]) {
      map.resize().clear();
      map.drawIce(values, { stride, landMask });
      map.drawIceEdge(values, { stride, level: 0.15 });
      map.drawGraticule();
      // Above the caption band that runs along the bottom of each panel.
      map.drawScaleBar({ km: 1000, y: map.h - 50 });
    }

    // The observed panel is labelled with the date only. The extent figure
    // in the snapshot belongs to the FORECAST field, so printing it under the
    // observed map would attribute a model number to an observation.
    setHTML('obsFoot', `${fmtDate(when)} &nbsp;·&nbsp; NSIDC analysis`);
    setHTML('predFoot', isNow
      ? `${fmtDate(when)} &nbsp;·&nbsp; initialisation state`
      : `${fmtDate(when)} &nbsp;·&nbsp; lead +${lead}d &nbsp;·&nbsp; `
        + `extent ${fmtCompact(L.extent_km2, 2)} km²`);
  }

  function select(lead) {
    current = lead;
    track.querySelectorAll('.tl-cell').forEach((b) =>
      b.classList.toggle('is-on', Number(b.dataset.lead) === lead));
    draw(lead);
  }
  function stop() {
    if (timer) clearInterval(timer);
    timer = null;
    setPlayButton(playBtn, false, 'Play the week');
  }
  function play() {
    if (timer) return;
    if (current >= last) select(0);
    setPlayButton(playBtn, true, 'Play the week');
    timer = setInterval(() => {
      if (current >= last) { stop(); return; }
      select(current + 1);
    }, 1150);
  }

  track.addEventListener('click', (e) => {
    const btn = e.target.closest('.tl-cell');
    if (!btn) return;
    stop();
    select(Number(btn.dataset.lead));
  });
  playBtn?.addEventListener('click', () => (timer ? stop() : play()));

  select(current);
  const redraw = () => draw(current);
  window.addEventListener('resize', redraw, { passive: true });
  onThemeChange(redraw);

  // Play the week once, the first time the maps come into view.
  whenVisible(obsCanvas.closest('.compare-pair'), () => {
    if (prefersReducedMotion()) return;
    select(0);
    play();
  }, 0.5);
}

/* --------------------------------------------- 03 iceberg trajectory --- */
/* One tracked berg's seven-day forecast from its last observed fix, with the
   50% and 90% circles growing as the days pass. The circles are the ones the
   console draws: the filter's own, with a moving berg's 90% circle widened
   by the conformal factor verified on held-out tracks. */
function renderTrajectory(D) {
  const canvas = document.getElementById('trajCanvas');
  const pd = D.posterior_demo;
  const s = pd?.series || [];
  if (!canvas || s.length < 2) return;

  const id = pd.iceberg_id || 'berg';
  const start = s[0];
  const lastDay = s[s.length - 1].lead_day;
  setText('trajLabel', `Iceberg ${id} · forecast from its fix on ${fmtDate(start.date)}`);

  // Frame the whole forecast and its widest circle.
  const lons = s.map((r) => r.lon);
  const lats = s.map((r) => r.lat);
  const cLon = (Math.min(...lons) + Math.max(...lons)) / 2;
  const cLat = (Math.min(...lats) + Math.max(...lats)) / 2;
  const reach = Math.max(...s.map((r) => haversineKm(cLon, cLat, r.lon, r.lat) + r.r90_km));
  const map = new PolarMap(canvas, {
    bounds: boundsAround(cLon, cLat, Math.max(60, reach * 1.35)), padding: 0,
  });

  // The observed track up to the forecast start (the snapshot keeps every
  // third fix), ending on the fix the forecast starts from.
  const tr = D.icebergs?.tracks?.[id];
  const obs = tr ? tr.dates.map((d, i) => ({ d, lon: tr.lon[i], lat: tr.lat[i] }))
    .filter((p) => p.d < start.date).slice(-10) : [];

  const days = document.getElementById('trajDays');
  const playBtn = document.getElementById('trajPlay');
  if (days) {
    days.innerHTML = s.map((r) => `<button type="button" class="traj__d"
      data-day="${r.lead_day}" aria-label="Day ${r.lead_day}">${
      r.lead_day === 0 ? 'Fix' : `+${r.lead_day}`}</button>`).join('');
  }

  const at = (t) => {
    const i = clamp(Math.floor(t), 0, s.length - 1);
    const j = Math.min(i + 1, s.length - 1);
    const f = clamp(t - i, 0, 1);
    const mix = (a, b) => a + (b - a) * f;
    return { lon: mix(s[i].lon, s[j].lon), lat: mix(s[i].lat, s[j].lat),
             r50: mix(s[i].r50_km, s[j].r50_km), r90: mix(s[i].r90_km, s[j].r90_km),
             day: i, date: s[i].date };
  };

  let t = prefersReducedMotion() ? lastDay : 0;
  let playing = false;
  let raf = null;
  let prev = 0;
  let holdUntil = 0;
  let onScreen = false;
  let wanted = false;              // playing, or would be if it were on screen

  function draw() {
    const blue = cssVar('--blue', '#4ea8ff');
    const cyan = cssVar('--cyan', '#5fe3d0');
    const ink = cssVar('--map-ink', 'rgba(238,244,250,0.8)');
    const p = at(t);
    const km = (v) => v * 1000 * map.scale;

    map.resize().clear();
    map.drawGraticule();
    const { ctx } = map;

    if (obs.length) {
      map.drawTrack(obs.map((o) => o.lon).concat(start.lon),
        obs.map((o) => o.lat).concat(start.lat),
        { color: ink, width: 1.3, dash: [2, 3] });
    }

    // The circles, 90% under 50%.
    const [cx, cy] = map.project(p.lon, p.lat);
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, km(p.r90), 0, Math.PI * 2);
    ctx.globalAlpha = 0.13; ctx.fillStyle = blue; ctx.fill();
    ctx.globalAlpha = 0.9; ctx.strokeStyle = blue; ctx.lineWidth = 1.6; ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, km(p.r50), 0, Math.PI * 2);
    ctx.globalAlpha = 0.16; ctx.fillStyle = cyan; ctx.fill();
    ctx.globalAlpha = 0.95; ctx.strokeStyle = cyan; ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]); ctx.stroke();
    ctx.restore();

    // The forecast path so far, a dot on each day passed. The days a few km
    // apart are too close to label; the day is read out below the map.
    const passed = s.filter((r) => r.lead_day <= t + 1e-6);
    map.drawTrack(passed.map((r) => r.lon).concat(p.lon),
      passed.map((r) => r.lat).concat(p.lat), { color: ink, width: 1.6 });
    ctx.save();
    passed.forEach((r) => {
      const [x, y] = map.project(r.lon, r.lat);
      ctx.fillStyle = r.lead_day === 0 ? ink : cyan;
      ctx.beginPath(); ctx.arc(x, y, r.lead_day === 0 ? 4 : 2.6, 0, Math.PI * 2); ctx.fill();
    });
    ctx.restore();
    map.drawIceberg(p.lon, p.lat, { lengthKm: 6, label: id });
    // Top right: the day readout and the tags hold the other corners.
    const barKm = 25;
    // On a narrow map the tags wrap to a second line; keep the bar below them.
    map.drawScaleBar({ km: barKm, x: map.w - 16 - barKm * 1000 * map.scale,
      y: map.w < 520 ? 96 : 58 });

    setText('trajDay', t < 0.02 ? 'Last fix' : `Day +${Math.min(Math.floor(t + 1e-6), lastDay)}`);
    setHTML('trajRead', `${fmtDate(p.date)} &nbsp;·&nbsp; 50% circle <b>${fmt(p.r50, 0)} km</b>`
      + ` &nbsp;·&nbsp; 90% circle <b>${fmt(p.r90, 0)} km</b>`);
    days?.querySelectorAll('.traj__d').forEach((b) =>
      b.classList.toggle('is-on', Number(b.dataset.day) === Math.round(t)));
  }

  function frame(now) {
    raf = null;
    if (!playing) return;
    const dt = Math.min(0.1, (now - prev) / 1000);
    prev = now;
    if (now < holdUntil) {
      raf = requestAnimationFrame(frame);
      return;
    }
    if (t >= lastDay) {
      t = 0;                                    // loop, after the hold
    } else {
      t = Math.min(lastDay, t + dt / 1.1);      // one day per 1.1 s
      if (t >= lastDay) holdUntil = now + 2600;
    }
    draw();
    raf = requestAnimationFrame(frame);
  }
  function play() {
    if (playing) return;
    playing = true; wanted = true;
    setPlayButton(playBtn, true, 'Play');
    if (t >= lastDay) t = 0;
    prev = performance.now();
    holdUntil = 0;
    raf = requestAnimationFrame(frame);
  }
  function pause(keepWanted = false) {
    playing = false;
    if (!keepWanted) wanted = false;
    if (raf) cancelAnimationFrame(raf);
    raf = null;
    setPlayButton(playBtn, false, 'Play');
  }

  playBtn?.addEventListener('click', () => (playing ? pause() : play()));
  days?.addEventListener('click', (e) => {
    const b = e.target.closest('.traj__d');
    if (!b) return;
    pause();
    t = Number(b.dataset.day);
    draw();
  });

  draw();
  window.addEventListener('resize', draw, { passive: true });
  onThemeChange(draw);

  // Plays while it is on screen, pauses while it is not.
  trackVisibility(canvas, (visible) => {
    onScreen = visible;
    if (!visible && playing) pause(true);
    else if (visible && wanted && !playing) play();
  });
  whenVisible(canvas, () => {
    if (!prefersReducedMotion() && onScreen) play();
    else if (!prefersReducedMotion()) wanted = true;
  });
}

/* ------------------------------------------------------ 07 case study --- */
/* The two figures are the replay's own (polaris/services/replay.py run over
   the real NSIDC record for December 2013) and count up when they scroll into
   view; the map is the observed ice on the day the ship was beset. */
function renderCase(D) {
  const sk = D.shokalskiy;
  if (!sk) return;
  const frames = (sk.frames || []).filter((f) => f.sic_field);
  const iBeset = frames.findIndex((f) => f.date === sk.incident_date);
  const beset = frames[iBeset];
  const before = frames[iBeset - 5];

  // Set the counters' targets from the data before initCounters runs.
  const lead = document.getElementById('caseLead');
  if (lead && sk.days_of_warning != null) lead.dataset.count = String(sk.days_of_warning);
  const sic = document.getElementById('caseSic');
  if (sic && beset) sic.dataset.count = beset.sic_at_vessel.toFixed(2);
  if (sk.first_warning_date) {
    const [, m, d] = sk.first_warning_date.split('-').map(Number);
    const months = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
      'August', 'September', 'October', 'November', 'December'];
    setText('caseFirst', `${d} ${months[m - 1]}`);
  }
  if (before) setText('caseSicBefore', before.sic_at_vessel.toFixed(2));

  const canvas = document.getElementById('caseTeaser');
  const frame = beset || frames.find((f) => f.sic_field);
  if (!canvas || !frame?.sic_field) return;
  const r = sk.region;
  const map = new PolarMap(canvas, {
    bounds: boundsAround(sk.incident_lon, sk.incident_lat, 620), padding: 4,
  });
  function draw() {
    map.resize().clear();
    map.drawIce(frame.sic_field, { row0: r.row0, col0: r.col0, stride: 1, landMask: r.land });
    map.drawIceEdge(frame.sic_field, { row0: r.row0, col0: r.col0, level: 0.15 });
    map.drawGraticule();
    if (sk.b09b) {
      map.drawIceberg(sk.b09b.mean_lon, sk.b09b.mean_lat, {
        lengthKm: sk.b09b.length_km, grounded: true, label: 'B09B',
      });
    }
    map.drawVessel(frame.lon, frame.lat, { color: '#ff3b30', size: 6, beset: true });
    // Labelled on the left: B09B's footprint fills the right of the vessel.
    const [vx, vy] = map.project(frame.lon, frame.lat);
    const { ctx } = map;
    ctx.save();
    ctx.font = '600 10px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.lineWidth = 3;
    ctx.strokeStyle = cssVar('--map-bg', '#04060b');
    ctx.strokeText('Shokalskiy · BESET', vx - 18, vy + 4);
    ctx.fillStyle = '#ff3b30';
    ctx.fillText('Shokalskiy · BESET', vx - 18, vy + 4);
    ctx.restore();
    map.drawScaleBar({ km: 200 });
  }
  draw();
  window.addEventListener('resize', draw, { passive: true });
  onThemeChange(draw);
}

/* ----------------------------------------------------------------- globe -- */
async function initGlobe(D, land) {
  const canvas = document.getElementById('globe');
  const hero = document.getElementById('hero');
  if (!canvas || !hero) return;

  if (!webglAvailable()) {
    canvas.style.display = 'none';
    hero.style.height = '120vh';
    document.querySelectorAll('.beat').forEach((b) => b.classList.add('is-on'));
    return;
  }

  let globe;
  try {
    globe = new AntarcticGlobe(canvas);
    await globe.init({
      land,
      hemisphere: D.hemisphere,
      iceKey: 'september_maximum',
      tracks: D.icebergs?.tracks,
    });
  } catch (err) {
    console.error('[polaris] globe failed', err);
    canvas.style.display = 'none';
    document.querySelectorAll('.beat').forEach((b) => b.classList.add('is-on'));
    return;
  }

  onThemeChange(() => globe.applyTheme());

  const beats = [...hero.querySelectorAll('.beat')];
  const scrollHint = document.getElementById('heroScroll');
  const hud = document.getElementById('heroHud');
  const legend = document.getElementById('heroLegend');

  onScroll(() => {
    const r = hero.getBoundingClientRect();
    const total = hero.offsetHeight - window.innerHeight;
    const p = clamp(-r.top / (total || 1), 0, 1);
    globe.setProgress(p);

    // Three beats, cross-faded across the runway.
    // Beat 1 starts at exactly 0 so the hero is never blank on load.
    const windows = [[0, 0.27], [0.32, 0.56], [0.63, 1.01]];
    beats.forEach((b, i) => {
      const [a, z] = windows[i] || [0, 0];
      b.classList.toggle('is-on', p >= a && p <= z);
    });

    if (scrollHint) scrollHint.style.opacity = p > 0.08 ? '0' : '1';
    if (hud) hud.style.opacity = p > 0.6 ? '0' : '1';
    if (legend) legend.style.opacity = p > 0.6 ? '0' : '1';
  });

  // Reuse the same globe class for the finale, at low opacity.
  const finaleCanvas = document.getElementById('finaleGlobe');
  if (finaleCanvas && !isMobile()) {
    try {
      const f = new AntarcticGlobe(finaleCanvas);
      await f.init({
        land, hemisphere: D.hemisphere, iceKey: 'february_minimum',
        tracks: D.icebergs?.tracks,
      });
      f.setProgress(1);
      onThemeChange(() => f.applyTheme());
      const finale = document.getElementById('finale');
      onScroll(() => {
        const p = scrollProgress(finale, { start: 0, end: 0.8 });
        f.setProgress(0.55 + p * 0.45);
      });
    } catch { /* finale globe is decorative; ignore failures */ }
  }
}

/* ---------------------------------------------------------------- scenes -- */
/** Station names, placed so that no two overprint: each name tries the
    right, then the left, then above and below its cross, and is left off
    only when all four collide with a name already drawn. */
function drawStations(map, stations) {
  const { ctx } = map;
  ctx.save();
  ctx.font = '9px ui-monospace, monospace';
  const placed = [];
  const clash = (b) => placed.some((p) => b.x < p.x + p.w && b.x + b.w > p.x
    && b.y < p.y + p.h && b.y + b.h > p.y);
  const boxes = stations.map((st) => {
    const [x, y] = map.project(st.lon, st.lat);
    const w = ctx.measureText(st.name).width + 2;
    return { st, sides: [
      ['right', { x: x + 5, y: y - 6, w, h: 11 }],
      ['left', { x: x - 7 - w, y: y - 6, w, h: 11 }],
      ['above', { x: x - w / 2, y: y - 16, w, h: 11 }],
      ['below', { x: x - w / 2, y: y + 4, w, h: 11 }],
    ] };
  });
  ctx.restore();
  for (const { st, sides } of boxes) {
    const pick = sides.find(([, b]) => !clash(b));
    if (pick) placed.push(pick[1]);
    map.drawStation(st.lon, st.lat, pick ? st.name : null,
      { labelSide: pick ? pick[0] : 'right' });
  }
}

function initScenes(D) {
  const canvas = document.getElementById('sceneCanvas');
  const stepsWrap = document.getElementById('steps');
  if (!canvas || !stepsWrap) return;

  const steps = [...stepsWrap.querySelectorAll('.step')];
  const hemi = D.hemisphere;
  const badge = document.getElementById('sceneBadge');
  const readout = document.getElementById('sceneReadout');
  const legendHost = document.getElementById('sceneLegend');
  if (legendHost) iceLegend(legendHost, { width: 150 });

  const map = new PolarMap(canvas, { bounds: ANTARCTIC_BOUNDS, padding: 10 });
  const stride = hemi?.stride || 4;

  // ---- fill in the step key-value blocks from real data
  const s = D.store || {};
  setText('kvCells', fmt(s.valid_cells));
  const feb = hemi?.fields?.february_minimum;
  const sep = hemi?.fields?.september_maximum;
  if (feb) {
    setText('kvMinLabel', `${fmtDate(feb.date)}, grid extent`);
    setText('kvMin', `${(feb.extent_km2 / 1e6).toFixed(2)} M km²`);
  }
  if (sep) {
    setText('kvMaxLabel', `${fmtDate(sep.date)}, grid extent`);
    setText('kvMax', `${(sep.extent_km2 / 1e6).toFixed(2)} M km²`);
  }
  if (feb && sep) setText('kvRatio', `${(sep.extent_km2 / feb.extent_km2).toFixed(1)}×`);
  setText('kvBergs', fmt(D.icebergs?.n_icebergs_total));
  setText('kvFixes', fmt(D.icebergs?.n_fixes_total));
  const longest = (D.icebergs?.summary || [])[0];
  if (longest) setText('kvLongest', `${longest.iceberg_id} · ${fmt(longest.path_length_km)} km`);

  // ---- a route: the long haul, where the three priorities genuinely differ
  const haul = D.routes?.weddell_haul;
  const haulVessel = haul && Object.values(haul.vessels || {}).find((v) => v.routable);
  const routeKv = document.getElementById('kvRoute');
  if (routeKv && haulVessel) {
    routeKv.innerHTML = `<div><span>Vessel</span><span>${haulVessel.name} (${haulVessel.ice_class})</span></div>`
      + haulVessel.options.map((o) => `<div>
        <span>${PROFILE_NAME[o.profile] || o.profile}</span>
        <span>${fmt(o.distance_km)} km · ${fmt(o.fuel_tonnes, 0)} t · risk ${o.risk_score}</span>
      </div>`).join('')
      + `<div><span>Planned on</span><span>${fmtDate(haul.date)} ice</span></div>`;
  }

  // ---- a refusal: Prydz Bay in September pack, per hull
  const winter = D.routes?.prydz_winter;
  const winterVessels = winter ? Object.values(winter.vessels || {}) : [];
  const limitOf = (cls) => (D.vessels || []).find((v) => v.ice_class === cls)?.max_sic;
  const refusalKv = document.getElementById('kvRefusal');
  if (refusalKv && winterVessels.length) {
    refusalKv.innerHTML = winterVessels.map((v) => {
      if (v.routable) {
        const best = v.options[0];
        return `<div><span>${v.name}</span><span>${fmt(best.distance_km)} km</span></div>`;
      }
      const m = /SIC=([0-9.]+)/.exec(v.reason || '');
      const lim = limitOf(v.ice_class);
      const why = m && lim != null
        ? ` · ${Math.round(Number(m[1]) * 100)}% ice, limit ${Math.round(lim * 100)}%` : '';
      return `<div><span>${v.name}</span><span style="color:var(--alert)">NO ROUTE${why}</span></div>`;
    }).join('') + `<div><span>Planned on</span><span>${fmtDate(winter.date)} ice</span></div>`;
  }

  const SCENES = [
    { ice: 'september_maximum', bounds: ANTARCTIC_BOUNDS, stations: true,
      tag: 'data', label: 'Observed · NSIDC-0051' },
    { ice: 'february_minimum', bounds: ANTARCTIC_BOUNDS, stations: true,
      tag: 'data', label: 'Observed · seasonal minimum' },
    { ice: 'september_maximum', bounds: ANTARCTIC_BOUNDS, tracks: true,
      tag: 'data', label: 'Observed berg tracks · BYU/NIC' },
    { ice: 'december', bounds: boundsAround(143.4, -66.3, 1500), tracks: true,
      focusB09B: true, tag: 'data', label: 'Commonwealth Bay · B09B grounded' },
    { ice: 'september_maximum', bounds: ANTARCTIC_BOUNDS, routes: 'haul',
      tag: 'model', label: 'Planned routes · A* on the ice field' },
    { ice: 'september_maximum', routes: 'refusal', tag: 'model',
      label: 'Ice-class gating · Prydz Bay, September',
      bounds: winter ? boundsAround((winter.origin[0] + winter.destination[0]) / 2,
        (winter.origin[1] + winter.destination[1]) / 2, 1300) : ANTARCTIC_BOUNDS },
  ];
  const routeColour = {
    SAFETY_FIRST: () => cssVar('--route-safe', '#3ddc97'),
    BALANCED: () => cssVar('--route-bal', '#4ea8ff'),
    SPEED_FIRST: () => cssVar('--route-fast', '#ffc857'),
  };

  let current = -1;

  function drawScene(idx) {
    const sc = SCENES[idx] || SCENES[0];
    const field = hemi?.fields?.[sc.ice];
    if (!field) return;

    map.setBounds(sc.bounds).clear();
    map.drawIce(field.values, { stride, landMask: hemi.land_mask });
    map.drawIceEdge(field.values, { stride, level: 0.15 });
    map.drawGraticule({ labels: idx === 0 });

    if (sc.stations) drawStations(map, D.stations || []);

    if (sc.tracks) {
      const tracks = D.icebergs?.tracks || {};
      const summary = D.icebergs?.summary || [];
      const groundedIds = new Set(summary.filter((q) => q.is_grounded).map((q) => q.iceberg_id));
      for (const [id, t] of Object.entries(tracks)) {
        const grounded = groundedIds.has(id);
        if (sc.focusB09B && id !== 'B09B' && grounded) continue;
        map.drawTrack(t.lon, t.lat, {
          color: grounded ? 'rgba(255,200,87,0.30)' : 'rgba(200,140,255,0.55)',
          width: grounded ? 1 : 1.4,
          head: !grounded, headColor: '#c88cff', headRadius: 2.5,
        });
      }
      if (sc.focusB09B && D.shokalskiy?.b09b) {
        const b = D.shokalskiy.b09b;
        map.drawIceberg(b.mean_lon, b.mean_lat, {
          lengthKm: b.length_km, grounded: true, label: 'B09B · grounded',
        });
        map.drawPoint(D.shokalskiy.incident_lon, D.shokalskiy.incident_lat,
          { r: 4, fill: '#ff3b30' });
      }
    }

    const voyage = sc.routes === 'haul' ? haul : sc.routes === 'refusal' ? winter : null;
    if (voyage) {
      const entries = Object.values(voyage.vessels || {});
      const routable = entries.filter((v) => v.routable);
      if (sc.routes === 'refusal') {
        // The corridor a stronger hull can use, greyed: the lighter hulls
        // are refused it, and the destination is marked as closed to them.
        if (routable[0]) {
          map.drawRoute(routable[0].options[0].waypoints, {
            color: 'rgba(120,140,160,0.55)', width: 1.6, dash: [5, 4], glow: false,
          });
        }
        map.drawPoint(voyage.origin[0], voyage.origin[1], { r: 4, fill: '#ff3b30' });
        map.drawPoint(voyage.destination[0], voyage.destination[1], { r: 5, fill: '#ff3b30' });
        const refused = entries.filter((v) => !v.routable).map((v) => v.ice_class
          .replace('_SUPER', ' Super'));
        if (refused.length) {
          const [dx, dy] = map.project(voyage.destination[0], voyage.destination[1]);
          const { ctx } = map;
          ctx.save();
          ctx.font = '600 10px ui-monospace, monospace';
          ctx.textAlign = 'left';
          ctx.lineWidth = 3;
          ctx.strokeStyle = cssVar('--map-bg', '#04060b');
          const text = `${refused.join(', ')}: NO ROUTE`;
          ctx.strokeText(text, dx + 9, dy + 4);
          ctx.fillStyle = '#ff3b30';
          ctx.fillText(text, dx + 9, dy + 4);
          ctx.restore();
        }
      } else if (routable[0]) {
        routable[0].options.forEach((o) => map.drawRoute(o.waypoints, {
          color: (routeColour[o.profile] || routeColour.BALANCED)(), width: 2.1,
        }));
        const ink = cssVar('--map-ink', '#eef4fa');
        map.drawPoint(voyage.origin[0], voyage.origin[1], { r: 4, fill: ink });
        map.drawPoint(voyage.destination[0], voyage.destination[1], { r: 4, fill: ink });
      }
      (voyage.icebergs || []).slice(0, 40).forEach((b) =>
        map.drawIceberg(b.lon, b.lat, { lengthKm: 14, uncertaintyKm: b.uncertainty_km }));
    }

    // Top right, clear of the readout that runs along the bottom left.
    const barKm = sc.bounds === ANTARCTIC_BOUNDS ? 1000 : 300;
    map.drawScaleBar({ km: barKm, x: map.w - 16 - barKm * 1000 * map.scale, y: 60 });

    // ---- overlay chrome
    if (badge) {
      badge.innerHTML =
        `<span class="tag tag--${sc.tag}">${sc.tag === 'data' ? 'Data' : 'Model'}</span>
         <span class="tag tag--fact" style="color:var(--faint)">${sc.label}</span>`;
    }
    if (readout) {
      const lines = [
        `<b>${fmtDate(field.date)}</b> · observed field`,
        `extent <b>${(field.extent_km2 / 1e6).toFixed(2)} M km²</b>`,
      ];
      if (voyage) lines.push(`routes planned on <b>${fmtDate(voyage.date)}</b> ice`);
      if (sc.routes === 'refusal' && voyage) {
        const all = Object.values(voyage.vessels || {});
        const blocked = all.filter((v) => !v.routable);
        if (blocked.length) {
          lines.push(`<span style="color:var(--alert)">${blocked.length} of ${all.length}
            hulls: NO ROUTE</span>`);
        }
      }
      readout.innerHTML = lines.join('<br>');
    }
  }

  function activate(idx) {
    if (idx === current) return;
    current = idx;
    steps.forEach((st, i) => st.classList.toggle('is-active', i === idx));
    drawScene(idx);
  }

  // Pick the step nearest the vertical centre of the viewport.
  onScroll(() => {
    const mid = window.innerHeight * 0.45;
    let best = 0, bestD = Infinity;
    steps.forEach((st, i) => {
      const rect = st.getBoundingClientRect();
      const d = Math.abs(rect.top + rect.height / 2 - mid);
      if (d < bestD) { bestD = d; best = i; }
    });
    activate(best);
  });

  window.addEventListener('resize', () => drawScene(current), { passive: true });
  // Canvases are pixels, not CSS, so they must be repainted on a theme change.
  onThemeChange(() => {
    if (legendHost) iceLegend(legendHost, { width: 150 });
    drawScene(current);
  });
  activate(0);
}

/* ------------------------------------------------------------------- nav -- */
function initNav() {
  const nav = document.getElementById('nav');
  const bar = document.getElementById('progressBar');
  const links = [...document.querySelectorAll('.nav__links a')];
  const pairs = links
    .map((a) => [a, document.querySelector(a.getAttribute('href'))])
    .filter(([, t]) => t);

  onScroll(() => {
    const y = window.scrollY;
    nav?.classList.toggle('is-stuck', y > window.innerHeight * 0.55);

    const doc = document.documentElement;
    const max = doc.scrollHeight - window.innerHeight;
    if (bar) bar.style.transform = `scaleX(${clamp(y / (max || 1), 0, 1)})`;

    // The linked section whose top is nearest above the fold is the one on
    // screen. The nav follows the problem statement, not page order, so the
    // last link passed is not necessarily the section being read.
    let active = null;
    let best = -Infinity;
    for (const [a, t] of pairs) {
      const top = t.getBoundingClientRect().top;
      if (top <= window.innerHeight * 0.35 && top > best) { best = top; active = a; }
    }
    links.forEach((a) => a.classList.toggle('is-active', a === active));
  });

  // Smooth in-page scrolling that respects reduced-motion.
  document.querySelectorAll('a[href^="#"]').forEach((a) => {
    a.addEventListener('click', (e) => {
      const id = a.getAttribute('href');
      if (id === '#' || id.length < 2) return;
      const t = document.querySelector(id);
      if (!t) return;
      e.preventDefault();
      t.scrollIntoView({
        behavior: prefersReducedMotion() ? 'auto' : 'smooth',
        block: 'start',
      });
    });
  });
}

/* ----------------------------------------------------------------- utils -- */
function setText(id, v) {
  const n = document.getElementById(id);
  if (n) n.textContent = v ?? '-';
}
function setHTML(id, v) {
  const n = document.getElementById(id);
  if (n) n.innerHTML = v ?? '-';
}

function showSnapshotError() {
  const hero = document.querySelector('.hero__content');
  if (!hero) return;
  const box = document.createElement('div');
  box.className = 'beat is-on';
  box.style.cssText = 'max-width:52ch;text-align:center;margin-inline:auto';
  box.innerHTML = `
    <h1 style="font-size:var(--t-h2);margin-bottom:1rem">Data snapshot not found</h1>
    <p class="lede muted">Generate it with:</p>
    <p class="mono" style="margin-top:1rem;color:var(--cyan);font-size:0.85rem">
      python -m scripts.export_presentation</p>
    <p class="muted" style="margin-top:1.5rem;font-size:0.9rem">
      Then serve this directory from the POLARIS API
      (<span class="mono">python -m scripts.serve</span>) rather than opening
      the file directly, so <span class="mono">fetch</span> can read it.</p>`;
  hero.innerHTML = '';
  hero.append(box);
}

/* ========================================================================== */
main().catch((err) => {
  console.error('[polaris]', err);
  finishBoot();
});
