/* ============================================================================
   POLARIS: Antarctic map renderer (Canvas 2D)

   Draws in true EPSG:3412 polar-stereographic metres, the same frame the
   backend computes in. Cells are placed from their grid indices rather than
   re-projected per pixel, so a cell lands exactly where the model put it.

   Deliberately not Mapbox/Cesium: there is no basemap to fetch, no API key,
   and the thing being visualised *is* our own gridded field. Rendering it
   ourselves is both lighter and more honest.
   ========================================================================= */

import {
  GRID, cssVar, fitCanvas, iceColorCss, lonLatToXY, riskColorCss, clamp,
} from './lib.js?v=e7b34e10';

/* Map surface colours come from CSS custom properties, so the canvases
   follow the light/dark theme without any duplicated palette here. */
const surface = () => cssVar('--map-bg', '#050a12');
const landFill = () => cssVar('--map-land', '#1b2431');

/** Projected extent of the full NSIDC Southern Hemisphere grid, in metres. */
export const FULL_BOUNDS = {
  xMin: GRID.xMin,
  xMax: GRID.xMin + GRID.nx * GRID.cell,
  yMin: GRID.yMax - GRID.ny * GRID.cell,
  yMax: GRID.yMax,
};

/** Bounds that frame the continent and the seasonal ice zone. */
export const ANTARCTIC_BOUNDS = {
  xMin: -3400000, xMax: 3400000, yMin: -3400000, yMax: 3400000,
};

export class PolarMap {
  constructor(canvas, { bounds = ANTARCTIC_BOUNDS, padding = 0 } = {}) {
    this.canvas = canvas;
    this.bounds = bounds;
    this.padding = padding;
    this.layers = {
      ice: true, land: true, graticule: true, stations: false,
      tracks: false, risk: false, routes: true, wind: false,
    };
    this.resize();
  }

  resize() {
    const { ctx, w, h } = fitCanvas(this.canvas);
    this.ctx = ctx; this.w = w; this.h = h;

    const b = this.bounds;
    const bw = b.xMax - b.xMin, bh = b.yMax - b.yMin;
    // Uniform scale so the projection is never distorted; letterbox instead.
    // Kept positive: a canvas measured mid-resize can be smaller than its
    // padding, and a negative scale turns every radius negative, which
    // canvas arc() rejects with an exception.
    this.scale = Math.max(1e-9, Math.min((w - this.padding * 2) / bw,
                                         (h - this.padding * 2) / bh));
    this.ox = w / 2 - ((b.xMin + b.xMax) / 2) * this.scale;
    this.oy = h / 2 + ((b.yMin + b.yMax) / 2) * this.scale;
    return this;
  }

  setBounds(bounds) { this.bounds = bounds; return this.resize(); }

  /** EPSG:3412 metres to canvas pixels. y is flipped: north is up. */
  px(x, y) { return [this.ox + x * this.scale, this.oy - y * this.scale]; }

  /** lon/lat degrees to canvas pixels. */
  project(lon, lat) {
    const { x, y } = lonLatToXY(lon, lat);
    return this.px(x, y);
  }

  /** Grid indices (row, col) in the FULL grid to canvas pixels. */
  cellPx(row, col) {
    return this.px(GRID.xMin + col * GRID.cell, GRID.yMax - row * GRID.cell);
  }

  clear(fill = null) {
    fill = fill || surface();
    const { ctx } = this;
    ctx.save();
    ctx.fillStyle = fill;
    ctx.fillRect(0, 0, this.w, this.h);
    ctx.restore();
    return this;
  }

  /* ------------------------------------------------------------ ice field -- */
  /**
   * Draw a gridded concentration field.
   *
   * `values` is a nested array. `row0`/`col0` give its offset in the full
   * grid and `stride` its downsampling factor, which together let us place
   * every cell without carrying per-cell coordinates.
   */
  drawIce(values, { row0 = 0, col0 = 0, stride = 1, alpha = 1,
                    landMask = null, threshold = 0.02 } = {}) {
    if (!values || !values.length) return this;
    const { ctx } = this;
    const step = GRID.cell * stride * this.scale;
    // Overdraw by a hair to avoid seams between adjacent cells.
    const size = Math.max(1, step + 0.6);

    ctx.save();
    ctx.globalAlpha = alpha;
    for (let i = 0; i < values.length; i++) {
      const row = values[i];
      if (!row) continue;
      const gy = row0 + i * stride;
      for (let j = 0; j < row.length; j++) {
        const gx = col0 + j * stride;
        const isLand = landMask?.[i]?.[j] === 1;
        const v = row[j];

        if (isLand) {
          ctx.fillStyle = landFill();
        } else {
          if (v === null || v === undefined || v < threshold) continue;
          ctx.fillStyle = iceColorCss(v);
        }
        const [x, y] = this.cellPx(gy, gx);
        ctx.fillRect(x, y, size, size);
      }
    }
    ctx.restore();
    return this;
  }

  /** Land-only pass, for when ice and land come from separate arrays. */
  drawLand(landMask, { row0 = 0, col0 = 0, stride = 1, fill = null } = {}) {
    if (!landMask) return this;
    fill = fill || landFill();
    const { ctx } = this;
    const step = GRID.cell * stride * this.scale;
    const size = Math.max(1, step + 0.6);
    ctx.save();
    ctx.fillStyle = fill;
    for (let i = 0; i < landMask.length; i++) {
      const row = landMask[i];
      if (!row) continue;
      for (let j = 0; j < row.length; j++) {
        if (row[j] !== 1) continue;
        const [x, y] = this.cellPx(row0 + i * stride, col0 + j * stride);
        ctx.fillRect(x, y, size, size);
      }
    }
    ctx.restore();
    return this;
  }

  /** Ice-edge contour at a given concentration. The line a navigator reads. */
  drawIceEdge(values, { row0 = 0, col0 = 0, stride = 1, level = 0.15,
                        color = 'rgba(120,215,255,0.85)', width = 1.4 } = {}) {
    if (!values || !values.length) return this;
    const { ctx } = this;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();

    // Marching-squares style edge detection between neighbouring cells: we
    // stroke the boundary between an above-threshold and below-threshold cell.
    const at = (i, j) => {
      const v = values[i]?.[j];
      return (v === null || v === undefined) ? null : v;
    };
    for (let i = 0; i < values.length - 1; i++) {
      for (let j = 0; j < (values[i]?.length || 0) - 1; j++) {
        const a = at(i, j), b = at(i, j + 1), c = at(i + 1, j);
        if (a === null) continue;
        const inA = a >= level;
        if (b !== null && (b >= level) !== inA) {
          const [x, y] = this.cellPx(row0 + i * stride,
                                     col0 + (j + 1) * stride);
          ctx.moveTo(x, y);
          ctx.lineTo(x, y + GRID.cell * stride * this.scale);
        }
        if (c !== null && (c >= level) !== inA) {
          const [x, y] = this.cellPx(row0 + (i + 1) * stride, col0 + j * stride);
          ctx.moveTo(x, y);
          ctx.lineTo(x + GRID.cell * stride * this.scale, y);
        }
      }
    }
    ctx.stroke();
    ctx.restore();
    return this;
  }

  /* ------------------------------------------------------------ graticule -- */
  drawGraticule({ color = null, keyColor = null, labels = false } = {}) {
    color = color || cssVar('--map-grat', 'rgba(150,185,220,0.10)');
    keyColor = keyColor || cssVar('--map-grat-key', 'rgba(95,227,208,0.24)');
    const { ctx } = this;
    ctx.save();
    ctx.lineWidth = 1;

    for (const lat of [-50, -60, -66.56, -70, -80]) {
      ctx.strokeStyle = lat === -66.56 ? keyColor : color;
      ctx.beginPath();
      for (let lon = -180; lon <= 180; lon += 2) {
        const [x, y] = this.project(lon, lat);
        if (lon === -180) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      if (labels && lat === -66.56) {
        const [lx, ly] = this.project(0, lat);
        ctx.fillStyle = keyColor;
        ctx.font = '10px ui-monospace, monospace';
        ctx.fillText('Antarctic Circle', lx + 6, ly - 5);
      }
    }
    ctx.strokeStyle = color;
    for (let lon = -180; lon < 180; lon += 30) {
      ctx.beginPath();
      for (let lat = -88; lat <= -40; lat += 1) {
        const [x, y] = this.project(lon, lat);
        if (lat === -88) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.restore();
    return this;
  }

  /* --------------------------------------------------------------- tracks -- */
  drawTrack(lons, lats, {
    color = 'rgba(95,227,208,0.55)', width = 1.3, dash = null,
    head = false, headColor = '#5fe3d0', headRadius = 3, upto = null,
  } = {}) {
    if (!lons || lons.length < 2) return this;
    const { ctx } = this;
    const n = upto === null ? lons.length : clamp(upto, 2, lons.length);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const [x, y] = this.project(lons[i], lats[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    if (head) {
      const [hx, hy] = this.project(lons[n - 1], lats[n - 1]);
      ctx.fillStyle = headColor;
      ctx.beginPath();
      ctx.arc(hx, hy, headRadius, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    return this;
  }

  /** A route drawn from [[lon,lat], ...] waypoints. */
  drawRoute(waypoints, {
    color = '#4ea8ff', width = 2.2, glow = true, dash = null,
    progress = 1,
  } = {}) {
    if (!waypoints || waypoints.length < 2) return this;
    const { ctx } = this;
    const n = Math.max(2, Math.round(waypoints.length * clamp(progress, 0, 1)));
    ctx.save();
    if (glow) {
      ctx.shadowColor = color;
      ctx.shadowBlur = 12;
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const [x, y] = this.project(waypoints[i][0], waypoints[i][1]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
    return this;
  }

  /* -------------------------------------------------------------- markers -- */
  drawIceberg(lon, lat, {
    lengthKm = 20, grounded = false, uncertaintyKm = 0, label = null,
    color = null,
  } = {}) {
    const { ctx } = this;
    const [x, y] = this.project(lon, lat);
    const rPx = Math.max(2.5, (lengthKm * 1000 * this.scale) / 2);
    // Grounded is already a square and drifting a circle, so both take
    // the same catalogue hue. Colour is reserved for severity.
    const fill = color || cssVar('--berg', '#b98cff');

    ctx.save();
    if (uncertaintyKm > 0) {
      const ur = uncertaintyKm * 1000 * this.scale;
      ctx.fillStyle = fill.replace(')', ', 0.10)').replace('rgb', 'rgba');
      ctx.strokeStyle = cssVar('--berg', '#b98cff');
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(x, y, ur, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.fillStyle = fill;
    if (grounded) {
      // Grounded bergs are square: fixed hazards, not drifting ones.
      ctx.fillRect(x - rPx, y - rPx, rPx * 2, rPx * 2);
      ctx.strokeStyle = cssVar('--map-bg', '#04060b');
      ctx.lineWidth = 1;
      ctx.strokeRect(x - rPx, y - rPx, rPx * 2, rPx * 2);
    } else {
      ctx.beginPath();
      ctx.arc(x, y, rPx, 0, Math.PI * 2);
      ctx.fill();
      // A ring in the chart's own background colour, so a berg stays legible
      // whether it sits on open water or on a saturated pack.
      ctx.strokeStyle = cssVar('--map-bg', '#04060b');
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
    if (label) {
      ctx.fillStyle = cssVar('--map-ink', 'rgba(238,244,250,0.9)');
      ctx.font = '600 10px ui-monospace, monospace';
      ctx.fillText(label, x + rPx + 4, y + 3);
    }
    ctx.restore();
    return this;
  }

  drawVessel(lon, lat, { color = null, size = 6, label = null,
                         beset = false, heading = null } = {}) {
    color = color || cssVar('--map-ink', '#ffffff');
    const { ctx } = this;
    const [x, y] = this.project(lon, lat);
    ctx.save();
    if (beset) {
      ctx.strokeStyle = 'rgba(255,59,48,0.75)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, y, size * 2.4, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.translate(x, y);
    if (heading !== null) ctx.rotate(heading);
    ctx.beginPath();
    ctx.moveTo(0, -size);
    ctx.lineTo(size * 0.62, size * 0.72);
    ctx.lineTo(0, size * 0.38);
    ctx.lineTo(-size * 0.62, size * 0.72);
    ctx.closePath();
    // Casing first. The sea-ice ramp runs from near-white to near-navy, so no
    // single fill contrasts along all of it; an outline in the chart's own
    // background is what keeps the hull readable wherever it happens to be.
    ctx.strokeStyle = cssVar('--map-bg', '#04060b');
    ctx.lineWidth = 2.4;
    ctx.lineJoin = 'round';
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.fill();
    ctx.restore();

    if (label) {
      ctx.save();
      ctx.fillStyle = color;
      ctx.font = '600 10px ui-monospace, monospace';
      ctx.fillText(label, x + size + 5, y - size);
      ctx.restore();
    }
    return this;
  }

  /** A station cross, and its name on the side given: 'right' (the default),
      'left', 'above' or 'below', so neighbouring names need not overprint. */
  drawStation(lon, lat, name, { color = null, labelSide = 'right' } = {}) {
    color = color || cssVar('--map-ink', 'rgba(238,244,250,0.72)');
    const { ctx } = this;
    const [x, y] = this.project(lon, lat);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(x - 3.5, y); ctx.lineTo(x + 3.5, y);
    ctx.moveTo(x, y - 3.5); ctx.lineTo(x, y + 3.5);
    ctx.stroke();
    if (name) {
      ctx.fillStyle = color;
      ctx.font = '9px ui-monospace, monospace';
      const at = {
        right: [x + 6, y + 3, 'left'], left: [x - 6, y + 3, 'right'],
        above: [x, y - 7, 'center'], below: [x, y + 13, 'center'],
      }[labelSide] || [x + 6, y + 3, 'left'];
      ctx.textAlign = at[2];
      ctx.fillText(name, at[0], at[1]);
    }
    ctx.restore();
    return this;
  }

  drawPoint(lon, lat, { r = 3, fill = '#4ea8ff', stroke = null } = {}) {
    const { ctx } = this;
    const [x, y] = this.project(lon, lat);
    ctx.save();
    ctx.fillStyle = fill;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.2; ctx.stroke(); }
    ctx.restore();
    return this;
  }

  /* ----------------------------------------------------------------- wind -- */
  /** Surface wind barbs from a thinned u/v field. */
  drawWind(u, v, { row0 = 0, col0 = 0, step = 6,
                   color = 'rgba(170,210,245,0.42)', scale = 5200 } = {}) {
    if (!u || !u.length) return this;
    const { ctx } = this;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    for (let i = 0; i < u.length; i++) {
      for (let j = 0; j < (u[i]?.length || 0); j++) {
        const uu = u[i][j], vv = v[i][j];
        const speed = Math.hypot(uu, vv);
        if (speed < 1.2) continue;
        const [x, y] = this.cellPx(row0 + i * step, col0 + j * step);
        // Eastward u is +x; northward v is -y on screen.
        const dx = uu * scale * this.scale;
        const dy = -vv * scale * this.scale;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + dx, y + dy);
        ctx.stroke();
        // Arrow head.
        const a = Math.atan2(dy, dx);
        const hl = Math.min(4, Math.hypot(dx, dy) * 0.35);
        ctx.beginPath();
        ctx.moveTo(x + dx, y + dy);
        ctx.lineTo(x + dx - hl * Math.cos(a - 0.4),
                   y + dy - hl * Math.sin(a - 0.4));
        ctx.moveTo(x + dx, y + dy);
        ctx.lineTo(x + dx - hl * Math.cos(a + 0.4),
                   y + dy - hl * Math.sin(a + 0.4));
        ctx.stroke();
      }
    }
    ctx.restore();
    return this;
  }

  /* ----------------------------------------------------------------- risk -- */
  /**
   * Risk field derived from concentration relative to a hull's rated limit.
   * This mirrors the backend's ice-risk term (cubic in the ratio) so the
   * picture agrees with the number the router actually optimised.
   */
  drawRisk(values, { row0 = 0, col0 = 0, stride = 1, maxSic = 0.85,
                     alpha = 0.62 } = {}) {
    if (!values || !values.length) return this;
    const { ctx } = this;
    const step = GRID.cell * stride * this.scale;
    const size = Math.max(1, step + 0.6);
    ctx.save();
    ctx.globalAlpha = alpha;
    for (let i = 0; i < values.length; i++) {
      const row = values[i];
      if (!row) continue;
      for (let j = 0; j < row.length; j++) {
        const v = row[j];
        if (v === null || v === undefined) continue;
        const ratio = clamp(v / maxSic, 0, 1);
        const risk = Math.pow(ratio, 3);
        if (risk < 0.04) continue;
        ctx.fillStyle = riskColorCss(risk);
        const [x, y] = this.cellPx(row0 + i * stride, col0 + j * stride);
        ctx.fillRect(x, y, size, size);
      }
    }
    ctx.restore();
    return this;
  }

  /* ---------------------------------------------------------------- scale -- */
  drawScaleBar({ km = 500, x = 16, y = null, color = null } = {}) {
    color = color || cssVar('--map-ink', 'rgba(200,220,240,0.6)');
    const { ctx } = this;
    const yy = y === null ? this.h - 22 : y;
    const len = km * 1000 * this.scale;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, yy); ctx.lineTo(x + len, yy);
    ctx.moveTo(x, yy - 4); ctx.lineTo(x, yy + 4);
    ctx.moveTo(x + len, yy - 4); ctx.lineTo(x + len, yy + 4);
    ctx.stroke();
    // The label sits ABOVE the bar, centred. Drawn at the old baseline of
    // yy + 3 the rule passed straight through the glyphs and read as a
    // strikethrough. A halo in the chart's background colour keeps it legible
    // over a saturated pack as well as over open water.
    ctx.font = '9px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.lineWidth = 3;
    ctx.strokeStyle = cssVar('--map-bg', '#04060b');
    ctx.strokeText(`${km} km`, x + len / 2, yy - 5);
    ctx.fillText(`${km} km`, x + len / 2, yy - 5);
    ctx.restore();
    return this;
  }

  /** Pixel to lon/lat, for hover readouts. */
  unproject(pxX, pxY) {
    const x = (pxX - this.ox) / this.scale;
    const y = (this.oy - pxY) / this.scale;
    return { x, y };
  }
}

/** Bounds centred on a lon/lat with a given half-width in km. */
export function boundsAround(lon, lat, halfKm) {
  const { x, y } = lonLatToXY(lon, lat);
  const h = halfKm * 1000;
  return { xMin: x - h, xMax: x + h, yMin: y - h, yMax: y + h };
}
