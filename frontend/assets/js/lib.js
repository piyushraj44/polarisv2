/* ============================================================================
   POLARIS shared library
   Projection maths, data loading, colour scales, scroll utilities.

   The polar-stereographic maths here mirrors polaris/grid.py exactly, so the
   browser places a cell in the same physical location the backend does. That
   matters: the ice fields, iceberg tracks and routes are all drawn in the same
   frame, and a mismatch would put a berg on the wrong side of a coastline.
   ========================================================================= */

/* ------------------------------------------------------------ constants -- */
export const GRID = {
  ny: 332, nx: 316,
  cell: 25000,          // metres
  xMin: -3950000,
  yMax: 4350000,
};

// EPSG:3412 is the NSIDC Sea Ice Polar Stereographic South projection.
// Hughes 1980 ellipsoid, true scale at 70 S, central meridian 0.
const A = 6378273.0;            // semi-major axis, m
const ECC = 0.081816153;        // eccentricity
const LAT_TS = -70.0;           // latitude of true scale

const D2R = Math.PI / 180;
const R2D = 180 / Math.PI;
export const EARTH_R_KM = 6371.0088;

/* --------------------------------------------------- polar stereographic -- */
function tsfn(lat) {
  const s = Math.sin(lat);
  return Math.tan(Math.PI / 4 - lat / 2) /
         Math.pow((1 - ECC * s) / (1 + ECC * s), ECC / 2);
}

const M_TS = (() => {
  const lat = Math.abs(LAT_TS) * D2R;
  return Math.cos(lat) / Math.sqrt(1 - ECC * ECC * Math.sin(lat) ** 2);
})();
const T_TS = tsfn(Math.abs(LAT_TS) * D2R);

/** Geodetic lon/lat (degrees) to EPSG:3412 metres. Southern hemisphere. */
export function lonLatToXY(lon, lat) {
  const absLat = Math.abs(lat) * D2R;
  const t = tsfn(absLat);
  const rho = A * M_TS * t / T_TS;
  const lam = lon * D2R;
  // South-polar aspect: y points toward the pole from below.
  return { x: rho * Math.sin(lam), y: rho * Math.cos(lam) };
}

/** EPSG:3412 metres back to lon/lat degrees. */
export function xyToLonLat(x, y) {
  const rho = Math.hypot(x, y);
  if (rho < 1e-6) return { lon: 0, lat: -90 };
  const t = rho * T_TS / (A * M_TS);
  let chi = Math.PI / 2 - 2 * Math.atan(t);
  // Series inversion (Snyder 3-15); three terms is far more than enough here.
  const e2 = ECC * ECC, e4 = e2 * e2, e6 = e4 * e2, e8 = e4 * e4;
  const lat = chi
    + (e2 / 2 + 5 * e4 / 24 + e6 / 12 + 13 * e8 / 360) * Math.sin(2 * chi)
    + (7 * e4 / 48 + 29 * e6 / 240 + 811 * e8 / 11520) * Math.sin(4 * chi)
    + (7 * e6 / 120 + 81 * e8 / 1120) * Math.sin(6 * chi);
  return { lon: Math.atan2(x, y) * R2D, lat: -lat * R2D };
}

/** Fractional grid indices (col, row) for a lon/lat. Not clipped. */
export function lonLatToGrid(lon, lat) {
  const { x, y } = lonLatToXY(lon, lat);
  return {
    col: (x - GRID.xMin) / GRID.cell,
    row: (GRID.yMax - y) / GRID.cell,
  };
}

/** Great-circle distance in km. */
export function haversineKm(lon1, lat1, lon2, lat2) {
  const dLat = (lat2 - lat1) * D2R, dLon = (lon2 - lon1) * D2R;
  const a = Math.sin(dLat / 2) ** 2 +
            Math.cos(lat1 * D2R) * Math.cos(lat2 * D2R) * Math.sin(dLon / 2) ** 2;
  return 2 * EARTH_R_KM * Math.asin(Math.sqrt(Math.min(1, a)));
}

/** Unit vector on a sphere from lon/lat, for the 3D globe. */
export function lonLatToVec3(lon, lat, radius = 1) {
  const phi = (90 - lat) * D2R;
  const theta = (lon + 180) * D2R;
  return {
    x: -radius * Math.sin(phi) * Math.cos(theta),
    y: radius * Math.cos(phi),
    z: radius * Math.sin(phi) * Math.sin(theta),
  };
}

/* ------------------------------------------------------------------ theme */
/**
 * Light/dark theme controller.
 *
 * Dark is the deliberate default: the whole presentation is designed as a
 * cinematic dark build, and a judge opening it on a light-mode laptop should
 * still see the intended thing. A stored choice always wins, and the choice is
 * applied before first paint by an inline snippet in each page's <head>, so
 * there is no flash of the wrong theme.
 */
const THEME_KEY = 'polaris-theme';
const themeListeners = new Set();

export function getTheme() {
  return document.documentElement.getAttribute('data-theme') === 'light'
    ? 'light' : 'dark';
}

export function setTheme(theme) {
  const next = theme === 'dark' ? 'dark' : 'light';
  const root = document.documentElement;
  // Light is the default, so it is the attribute that gets SET; removing it
  // would fall back to the dark :root block.
  if (next === 'light') root.setAttribute('data-theme', 'light');
  else root.removeAttribute('data-theme');
  try { localStorage.setItem(THEME_KEY, next); } catch { /* private mode */ }

  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute('content', next === 'light' ? '#eef2f7' : '#04060b');

  themeListeners.forEach((fn) => {
    try { fn(next); } catch (err) { console.error('[polaris/theme]', err); }
  });
  return next;
}

export function toggleTheme() {
  return setTheme(getTheme() === 'light' ? 'dark' : 'light');
}

/** Subscribe to theme changes. Returns an unsubscribe function. */
export function onThemeChange(fn) {
  themeListeners.add(fn);
  return () => themeListeners.delete(fn);
}

/** Wire every [data-theme-toggle] button on the page. */
export function initThemeToggle() {
  document.querySelectorAll('[data-theme-toggle]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const now = toggleTheme();
      btn.setAttribute('aria-label',
        now === 'light' ? 'Switch to dark theme' : 'Switch to light theme');
      btn.setAttribute('aria-pressed', String(now === 'light'));
    });
    btn.setAttribute('aria-pressed', String(getTheme() === 'light'));
  });
}

/** Read a CSS custom property off :root, so canvases follow the theme. */
export function cssVar(name, fallback = '') {
  const v = getComputedStyle(document.documentElement)
    .getPropertyValue(name).trim();
  return v || fallback;
}

/* ---------------------------------------------------------- colour scales */
/**
 * Sea-ice concentration colour ramp.
 * Modelled on how NSIDC renders passive-microwave concentration: deep water
 * through to near-white pack. Deliberately not a rainbow. A perceptually
 * ordered ramp is the difference between a chart and a decoration.
 */
const ICE_STOPS_DARK = [
  [0.00, [5, 18, 31]],
  [0.15, [10, 52, 85]],
  [0.30, [16, 88, 140]],
  [0.50, [30, 125, 180]],
  [0.70, [110, 180, 220]],
  [0.85, [180, 218, 238]],
  [1.00, [244, 251, 255]],
];

/**
 * Light-theme ramp. The dark ramp runs dark water to white ice, which is
 * unreadable on a pale page: white ice would vanish into the background. The
 * light ramp therefore runs the other way, pale open water to saturated deep
 * blue pack, which is the convention printed ice charts use and stays
 * perceptually ordered.
 */
const ICE_STOPS_LIGHT = [
  [0.00, [247, 251, 254]],
  [0.15, [214, 233, 247]],
  [0.30, [168, 208, 238]],
  [0.50, [106, 174, 222]],
  [0.70, [53, 133, 196]],
  [0.85, [46, 112, 172]],
  [1.00, [28, 82, 134]],
];

function rampLookup(stops, t) {
  t = Math.max(0, Math.min(1, t));
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const [t0, c0] = stops[i - 1], [t1, c1] = stops[i];
      const f = (t - t0) / (t1 - t0 || 1);
      return [
        Math.round(c0[0] + f * (c1[0] - c0[0])),
        Math.round(c0[1] + f * (c1[1] - c0[1])),
        Math.round(c0[2] + f * (c1[2] - c0[2])),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

export function iceColor(sic) {
  return rampLookup(getTheme() === 'light' ? ICE_STOPS_LIGHT : ICE_STOPS_DARK,
                    sic);
}

/** The stops for the active theme, for gradient legends. */
export function iceStops() {
  return getTheme() === 'light' ? ICE_STOPS_LIGHT : ICE_STOPS_DARK;
}

export function iceColorCss(sic, alpha = 1) {
  const [r, g, b] = iceColor(sic);
  return `rgba(${r},${g},${b},${alpha})`;
}

/** Risk ramp: green through amber to red. Used for the risk field overlay. */
const RISK_STOPS = [
  [0.00, [61, 220, 151]],
  [0.35, [255, 200, 87]],
  [0.65, [255, 159, 67]],
  [1.00, [255, 59, 48]],
];
export function riskColor(t) { return rampLookup(RISK_STOPS, t); }
export function riskColorCss(t, alpha = 1) {
  const [r, g, b] = riskColor(t);
  return `rgba(${r},${g},${b},${alpha})`;
}

export function riskBand(score) {
  if (score < 20) return 'low';
  if (score < 45) return 'moderate';
  if (score < 70) return 'high';
  return 'severe';
}

export const SEVERITY_COLOR = {
  info: 'var(--dim)',
  caution: 'var(--caution)',
  warning: 'var(--warn)',
  critical: 'var(--critical)',
};

/* ------------------------------------------------------------- formatting */
export function fmt(n, digits = 0) {
  if (n === null || n === undefined || !isFinite(n)) return '-';
  return Number(n).toLocaleString('en-US', {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
  });
}

/** Compact large numbers: 16 960 000 km² becomes "16.96M". */
export function fmtCompact(n, digits = 2) {
  if (n === null || n === undefined || !isFinite(n)) return '-';
  const abs = Math.abs(n);
  if (abs >= 1e9) return (n / 1e9).toFixed(digits) + 'B';
  if (abs >= 1e6) return (n / 1e6).toFixed(digits) + 'M';
  if (abs >= 1e3) return (n / 1e3).toFixed(digits) + 'k';
  return n.toFixed(digits);
}

export function fmtPct(x, digits = 1) {
  if (x === null || x === undefined || !isFinite(x)) return '-';
  return (x * 100).toFixed(digits) + '%';
}

export function fmtSigned(x, digits = 1) {
  if (x === null || x === undefined || !isFinite(x)) return '-';
  return (x >= 0 ? '+' : '') + (x * 100).toFixed(digits) + '%';
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

export function fmtDate(iso, opts = {}) {
  if (!iso) return '-';
  const [y, m, d] = iso.slice(0, 10).split('-').map(Number);
  if (opts.short) return `${d} ${MONTHS[m - 1]}`;
  if (opts.noYear) return `${d} ${MONTHS[m - 1]}`;
  return `${d} ${MONTHS[m - 1]} ${y}`;
}

export function fmtCoord(lat, lon) {
  const la = `${Math.abs(lat).toFixed(2)}°${lat < 0 ? 'S' : 'N'}`;
  const lo = `${Math.abs(lon).toFixed(2)}°${lon < 0 ? 'W' : 'E'}`;
  return `${la}, ${lo}`;
}

/* ------------------------------------------------------------------ data */
let _snapshot = null;
let _snapshotPromise = null;

/** Load the static presentation snapshot once, and cache it. */
export function loadSnapshot() {
  if (_snapshot) return Promise.resolve(_snapshot);
  if (_snapshotPromise) return _snapshotPromise;
  // The URL carries the asset stamp (scripts.bump_assets hashes the snapshot
  // too), so a new export is never served from an old cache.
  _snapshotPromise = fetch('data/presentation.json?v=e7b34e10', { cache: 'force-cache' })
    .then((r) => {
      if (!r.ok) throw new Error(`snapshot ${r.status}`);
      return r.json();
    })
    .then((d) => { _snapshot = d; return d; })
    .catch((err) => {
      console.error('[polaris] snapshot unavailable', err);
      throw err;
    });
  return _snapshotPromise;
}

export function loadGeoJSON(name) {
  return fetch(`data/${name}.geojson`, { cache: 'force-cache' })
    .then((r) => (r.ok ? r.json() : null))
    .catch(() => null);
}

/** Base URL of the live API, if one is reachable. */
export const API = (() => {
  const { protocol, hostname, port } = window.location;
  if (protocol === 'file:') return 'http://127.0.0.1:8000/api/v1';
  // Served by the FastAPI app itself: same origin.
  return `${protocol}//${hostname}${port ? ':' + port : ''}/api/v1`;
})();

/** Call the live API. Returns null rather than throwing, so the
    presentation degrades gracefully when the backend is not running. */
export async function api(path, opts = {}) {
  try {
    const res = await fetch(`${API}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...opts,
      body: opts.body ? JSON.stringify(opts.body) : undefined,
    });
    const json = await res.json().catch(() => null);
    if (!res.ok) return { ok: false, status: res.status, error: json };
    return { ok: true, data: json };
  } catch {
    return { ok: false, status: 0, error: { message: 'API unreachable' } };
  }
}

/* ------------------------------------------------------------------ scroll */
/** Reveal elements as they enter the viewport. Idempotent. */
export function initReveal(root = document) {
  const items = root.querySelectorAll('[data-reveal]:not(.is-in)');
  if (!items.length) return;

  if (!('IntersectionObserver' in window)) {
    items.forEach((el) => el.classList.add('is-in'));
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add('is-in');
      io.unobserve(entry.target);
    });
  }, { rootMargin: '0px 0px -12% 0px', threshold: 0.08 });

  items.forEach((el) => io.observe(el));
}

/** Count a number up when it scrolls into view. */
export function initCounters(root = document) {
  const els = root.querySelectorAll('[data-count]:not([data-counted])');
  if (!els.length || !('IntersectionObserver' in window)) {
    els.forEach((el) => {
      el.textContent = formatCount(el);
      el.setAttribute('data-counted', '1');
    });
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      const el = entry.target;
      io.unobserve(el);
      el.setAttribute('data-counted', '1');
      animateCount(el);
    });
  }, { threshold: 0.4 });
  els.forEach((el) => io.observe(el));
}

function formatCount(el) {
  const target = parseFloat(el.dataset.count);
  const digits = parseInt(el.dataset.digits || '0', 10);
  return el.dataset.compact === 'true'
    ? fmtCompact(target, digits) : fmt(target, digits);
}

function animateCount(el) {
  const target = parseFloat(el.dataset.count);
  if (!isFinite(target)) return;
  const digits = parseInt(el.dataset.digits || '0', 10);
  const compact = el.dataset.compact === 'true';
  const dur = parseInt(el.dataset.dur || '1500', 10);
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduce) { el.textContent = formatCount(el); return; }

  const t0 = performance.now();
  function step(now) {
    const p = Math.min(1, (now - t0) / dur);
    // easeOutExpo: fast start, long settle. Reads as instrument spin-up.
    const e = p === 1 ? 1 : 1 - Math.pow(2, -10 * p);
    const v = target * e;
    el.textContent = compact ? fmtCompact(v, digits) : fmt(v, digits);
    if (p < 1) requestAnimationFrame(step);
    else el.textContent = formatCount(el);
  }
  requestAnimationFrame(step);
}

/* ------------------------------------------------------------------ misc */
export function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
export function lerp(a, b, t) { return a + (b - a) * t; }
export function invLerp(a, b, v) { return b === a ? 0 : (v - a) / (b - a); }
export function smoothstep(t) { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); }

/** Progress of an element through the viewport, 0 before to 1 after. */
export function scrollProgress(el, { start = 0, end = 1 } = {}) {
  const r = el.getBoundingClientRect();
  const vh = window.innerHeight;
  const total = r.height + vh;
  const seen = vh - r.top;
  const raw = clamp(seen / total, 0, 1);
  return clamp(invLerp(start, end, raw), 0, 1);
}

export function onScroll(fn) {
  let queued = false;
  function handler() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; fn(); });
  }
  window.addEventListener('scroll', handler, { passive: true });
  window.addEventListener('resize', handler, { passive: true });
  fn();
  return () => {
    window.removeEventListener('scroll', handler);
    window.removeEventListener('resize', handler);
  };
}

/** Size a canvas to its CSS box at device pixel ratio. Returns the 2D ctx. */
export function fitCanvas(canvas, maxDpr = 2) {
  const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height, dpr };
}

export function prefersReducedMotion() {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export function isMobile() { return window.innerWidth < 760; }

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else if (k === 'html') node.innerHTML = v;
    else if (k.startsWith('on') && typeof v === 'function') {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (v !== null && v !== undefined) node.setAttribute(k, v);
  }
  children.flat().forEach((c) => {
    if (c === null || c === undefined) return;
    node.append(typeof c === 'string' || typeof c === 'number'
      ? document.createTextNode(String(c)) : c);
  });
  return node;
}
