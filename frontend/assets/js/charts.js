/* ============================================================================
   POLARIS: SVG charts

   Hand-rolled rather than D3. Each chart type here is 40 lines of path maths
   and a fixed axis; pulling in a 90 KB library to draw six line charts would
   be the wrong trade. Everything is inline SVG, so it is crisp at 4K, themed
   by CSS variables, and animates by stroke-dashoffset with no runtime cost.
   ========================================================================= */

import { clamp, fmt, fmtDate, iceStops } from './lib.js?v=e7b34e10';

const NS = 'http://www.w3.org/2000/svg';

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) node.setAttribute(k, String(v));
  }
  return node;
}

function makeSvg(w, h, cls = '', label = '') {
  const svg = svgEl('svg', {
    viewBox: `0 0 ${w} ${h}`,
    preserveAspectRatio: 'xMidYMid meet',
    class: cls,
    // A decorative chart is hidden outright; a meaningful one is named.
    // role="img" with no accessible name announces as an unlabelled graphic.
    role: label ? 'img' : 'presentation',
    'aria-label': label || null,
    'aria-hidden': label ? null : 'true',
  });
  svg.style.width = '100%';
  svg.style.height = 'auto';
  svg.style.overflow = 'visible';
  return svg;
}

function niceCeil(v) {
  if (v <= 0) return 1;
  const mag = Math.pow(10, Math.floor(Math.log10(v)));
  const n = v / mag;
  const step = n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10;
  return step * mag;
}

/* ==========================================================================
   Multi-series line chart. Used for RMSE-by-lead-day and drift error growth.
   ======================================================================== */
export function lineChart(container, {
  series,                  // [{ name, values: [{x,y}], color, dash, width }]
  xLabel = '', yLabel = '',
  yMax = null, yMin = 0,
  width = 720, height = 340,
  pad = { t: 18, r: 20, b: 46, l: 62 },
  xTicks = null, yTicksCount = 5,
  formatY = (v) => fmt(v, 2),
  formatX = (v) => String(v),
  animate = true,
  markers = true,
  label = '',
} = {}) {
  container.innerHTML = '';
  const svg = makeSvg(width, height, '', label
    || `Line chart of ${series.map((s) => s.name).filter(Boolean).join(', ')}`
       + `${yLabel ? `. Vertical axis ${yLabel}` : ''}`
       + `${xLabel ? `. Horizontal axis ${xLabel}` : ''}`);

  const allX = series.flatMap((s) => s.values.map((p) => p.x));
  const allY = series.flatMap((s) => s.values.map((p) => p.y));
  const x0 = Math.min(...allX), x1 = Math.max(...allX);
  const hi = yMax !== null ? yMax : niceCeil(Math.max(...allY) * 1.08);
  const lo = yMin;

  const iw = width - pad.l - pad.r;
  const ih = height - pad.t - pad.b;
  const sx = (v) => pad.l + ((v - x0) / (x1 - x0 || 1)) * iw;
  const sy = (v) => pad.t + ih - ((v - lo) / (hi - lo || 1)) * ih;

  // ---- grid + y axis
  for (let i = 0; i <= yTicksCount; i++) {
    const v = lo + ((hi - lo) * i) / yTicksCount;
    const y = sy(v);
    svg.append(svgEl('line', {
      x1: pad.l, x2: width - pad.r, y1: y, y2: y,
      stroke: 'var(--line-faint)', 'stroke-width': 1,
    }));
    const t = svgEl('text', {
      x: pad.l - 10, y: y + 3.5, 'text-anchor': 'end',
      fill: 'var(--faint)', 'font-size': 10,
      'font-family': 'var(--font-mono)',
    });
    t.textContent = formatY(v);
    svg.append(t);
  }

  // ---- x axis
  const ticks = xTicks || Array.from(
    { length: Math.min(9, x1 - x0 + 1) }, (_, i) => x0 + i);
  ticks.forEach((v) => {
    const x = sx(v);
    svg.append(svgEl('line', {
      x1: x, x2: x, y1: pad.t + ih, y2: pad.t + ih + 5,
      stroke: 'var(--line-strong)', 'stroke-width': 1,
    }));
    const t = svgEl('text', {
      x, y: pad.t + ih + 19, 'text-anchor': 'middle',
      fill: 'var(--faint)', 'font-size': 10,
      'font-family': 'var(--font-mono)',
    });
    t.textContent = formatX(v);
    svg.append(t);
  });
  svg.append(svgEl('line', {
    x1: pad.l, x2: width - pad.r, y1: pad.t + ih, y2: pad.t + ih,
    stroke: 'var(--line-strong)', 'stroke-width': 1,
  }));

  // ---- axis titles
  if (xLabel) {
    const t = svgEl('text', {
      x: pad.l + iw / 2, y: height - 6, 'text-anchor': 'middle',
      fill: 'var(--dim)', 'font-size': 10.5,
      'font-family': 'var(--font-mono)', 'letter-spacing': '0.1em',
    });
    t.textContent = xLabel.toUpperCase();
    svg.append(t);
  }
  if (yLabel) {
    const t = svgEl('text', {
      x: 12, y: pad.t + ih / 2, 'text-anchor': 'middle',
      fill: 'var(--dim)', 'font-size': 10.5,
      'font-family': 'var(--font-mono)', 'letter-spacing': '0.1em',
      transform: `rotate(-90 12 ${pad.t + ih / 2})`,
    });
    t.textContent = yLabel.toUpperCase();
    svg.append(t);
  }

  // ---- series
  series.forEach((s, si) => {
    const d = s.values
      .map((p, i) => `${i ? 'L' : 'M'}${sx(p.x).toFixed(2)},${sy(p.y).toFixed(2)}`)
      .join(' ');
    const path = svgEl('path', {
      d, fill: 'none', stroke: s.color || 'var(--blue)',
      'stroke-width': s.width || 2,
      'stroke-linecap': 'round', 'stroke-linejoin': 'round',
      'stroke-dasharray': s.dash || null,
    });
    if (animate && !s.dash) {
      // Draw-on. Approximate length is fine for a dashoffset animation.
      const len = iw * 1.6;
      path.style.strokeDasharray = String(len);
      path.style.strokeDashoffset = String(len);
      path.style.transition =
        `stroke-dashoffset 1.4s var(--ease-out) ${si * 160}ms`;
      requestAnimationFrame(() => requestAnimationFrame(() => {
        path.style.strokeDashoffset = '0';
      }));
    }
    svg.append(path);

    if (markers) {
      s.values.forEach((p) => {
        const c = svgEl('circle', {
          cx: sx(p.x), cy: sy(p.y), r: 2.6,
          fill: 'var(--void)', stroke: s.color || 'var(--blue)',
          'stroke-width': 1.5,
        });
        const title = svgEl('title');
        title.textContent = `${s.name} · lead ${p.x}: ${formatY(p.y)}`;
        c.append(title);
        svg.append(c);
      });
    }
  });

  container.append(svg);
  if (series.length > 1) container.append(legend(series));
  return svg;
}

function legend(series) {
  const wrap = document.createElement('div');
  wrap.className = 'chart-legend';
  series.forEach((s) => {
    const item = document.createElement('span');
    item.className = 'chart-legend__item';
    const sw = document.createElement('i');
    sw.style.background = s.color || 'var(--blue)';
    if (s.dash) {
      sw.style.background = 'transparent';
      sw.style.borderTop = `2px dashed ${s.color || 'var(--blue)'}`;
      sw.style.height = '0';
    }
    item.append(sw, document.createTextNode(s.name));
    wrap.append(item);
  });
  return wrap;
}

/* ==========================================================================
   Diverging bar chart: skill against a baseline, where sign matters.
   Negative bars point left and are coloured as a loss. That the day-1 bar is
   negative is the point, not something to hide.
   ======================================================================== */
export function skillBars(container, {
  rows,                    // [{ label, value }]  value is a fraction
  width = 720, rowH = 40,
  pad = { t: 26, r: 74, b: 26, l: 86 },
  posColor = 'var(--ok)', negColor = 'var(--alert)',
  domain = null,
  label = '',
} = {}) {
  container.innerHTML = '';
  const height = pad.t + pad.b + rows.length * rowH;
  const svg = makeSvg(width, height, '', label
    || 'Bar chart of fractional skill against the baseline, by lead day');
  const iw = width - pad.l - pad.r;

  const maxAbs = domain || niceCeil(
    Math.max(...rows.map((r) => Math.abs(r.value))) * 1.15);
  const zero = pad.l + iw / 2;
  const scale = (iw / 2) / maxAbs;

  // Zero line
  svg.append(svgEl('line', {
    x1: zero, x2: zero, y1: pad.t - 8, y2: height - pad.b + 4,
    stroke: 'var(--line-strong)', 'stroke-width': 1,
  }));
  const zl = svgEl('text', {
    x: zero, y: pad.t - 14, 'text-anchor': 'middle',
    fill: 'var(--faint)', 'font-size': 9.5,
    'font-family': 'var(--font-mono)', 'letter-spacing': '0.1em',
  });
  zl.textContent = 'NO BETTER THAN BASELINE';
  svg.append(zl);

  rows.forEach((r, i) => {
    const y = pad.t + i * rowH + rowH / 2;
    const w = Math.abs(r.value) * scale;
    const pos = r.value >= 0;
    const bar = svgEl('rect', {
      x: pos ? zero : zero - w, y: y - 9, width: 0, height: 18,
      fill: pos ? posColor : negColor, opacity: 0.85, rx: 1,
    });
    svg.append(bar);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      bar.style.transition = `width 0.9s var(--ease-out) ${i * 70}ms,
                              x 0.9s var(--ease-out) ${i * 70}ms`;
      bar.setAttribute('width', w.toFixed(1));
    }));

    const lab = svgEl('text', {
      x: pad.l - 12, y: y + 4, 'text-anchor': 'end',
      fill: 'var(--dim)', 'font-size': 11,
      'font-family': 'var(--font-mono)',
    });
    lab.textContent = r.label;
    svg.append(lab);

    const val = svgEl('text', {
      x: pos ? zero + w + 9 : zero - w - 9, y: y + 4,
      'text-anchor': pos ? 'start' : 'end',
      fill: pos ? posColor : negColor, 'font-size': 11.5,
      'font-family': 'var(--font-mono)', 'font-weight': 600,
    });
    val.textContent = `${r.value >= 0 ? '+' : ''}${(r.value * 100).toFixed(1)}%`;
    svg.append(val);
  });

  container.append(svg);
  return svg;
}

/* ==========================================================================
   Area chart for the observed sea-ice extent record, with split shading.
   ======================================================================== */
export function extentChart(container, {
  data,                    // [{ date, extent_km2 }]
  splits = null,           // { train:[a,b], val:[a,b], test:[a,b] }
  width = 1180, height = 300,
  pad = { t: 20, r: 24, b: 42, l: 62 },
  annotations = [],        // [{ date, label, color }]
  label = '',
} = {}) {
  container.innerHTML = '';
  const svg = makeSvg(width, height, '', label
    || 'Time series of daily Southern Hemisphere sea-ice extent');
  const iw = width - pad.l - pad.r;
  const ih = height - pad.t - pad.b;

  const t = (iso) => new Date(iso + 'T00:00:00Z').getTime();
  const x0 = t(data[0].date), x1 = t(data[data.length - 1].date);
  const hi = 22e6;

  const sx = (ms) => pad.l + ((ms - x0) / (x1 - x0)) * iw;
  const sy = (v) => pad.t + ih - (v / hi) * ih;

  // Split bands: makes the chronological train/val/test discipline visible.
  if (splits) {
    const bands = [
      ['train', 'rgba(78,168,255,0.05)', 'TRAIN'],
      ['val', 'rgba(95,227,208,0.05)', 'VAL'],
      ['test', 'rgba(200,140,255,0.07)', 'TEST'],
    ];
    bands.forEach(([key, fill, label]) => {
      const s = splits[key];
      if (!s) return;
      const a = clamp(sx(t(s[0])), pad.l, width - pad.r);
      const b = clamp(sx(t(s[1])), pad.l, width - pad.r);
      svg.append(svgEl('rect', {
        x: a, y: pad.t, width: Math.max(0, b - a), height: ih, fill,
      }));
      const lt = svgEl('text', {
        x: (a + b) / 2, y: pad.t + 13, 'text-anchor': 'middle',
        fill: 'var(--ghost)', 'font-size': 9,
        'font-family': 'var(--font-mono)', 'letter-spacing': '0.18em',
      });
      lt.textContent = label;
      svg.append(lt);
    });
  }

  // y grid at 5 Mkm² intervals
  for (let v = 0; v <= hi; v += 5e6) {
    const y = sy(v);
    svg.append(svgEl('line', {
      x1: pad.l, x2: width - pad.r, y1: y, y2: y,
      stroke: 'var(--line-faint)', 'stroke-width': 1,
    }));
    const lt = svgEl('text', {
      x: pad.l - 9, y: y + 3.5, 'text-anchor': 'end',
      fill: 'var(--faint)', 'font-size': 10,
      'font-family': 'var(--font-mono)',
    });
    lt.textContent = `${(v / 1e6).toFixed(0)}M`;
    svg.append(lt);
  }

  // Area + line
  const pts = data.map((d) => [sx(t(d.date)), sy(d.extent_km2)]);
  const area = `M${pts[0][0]},${pad.t + ih} ` +
    pts.map((p) => `L${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ') +
    ` L${pts[pts.length - 1][0]},${pad.t + ih} Z`;

  const grad = svgEl('linearGradient', {
    id: 'extentGrad', x1: 0, y1: 0, x2: 0, y2: 1,
  });
  grad.append(svgEl('stop', {
    offset: '0%', 'stop-color': '#4ea8ff', 'stop-opacity': 0.38,
  }));
  grad.append(svgEl('stop', {
    offset: '100%', 'stop-color': '#4ea8ff', 'stop-opacity': 0.02,
  }));
  const defs = svgEl('defs');
  defs.append(grad);
  svg.append(defs);

  svg.append(svgEl('path', { d: area, fill: 'url(#extentGrad)' }));
  svg.append(svgEl('path', {
    d: pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' '),
    fill: 'none', stroke: '#8fd0ff', 'stroke-width': 1.2,
  }));

  // x axis: year ticks
  const years = [...new Set(data.map((d) => d.date.slice(0, 4)))];
  years.forEach((y) => {
    const ms = t(`${y}-01-01`);
    if (ms < x0 || ms > x1) return;
    const x = sx(ms);
    svg.append(svgEl('line', {
      x1: x, x2: x, y1: pad.t + ih, y2: pad.t + ih + 5,
      stroke: 'var(--line-strong)',
    }));
    const lt = svgEl('text', {
      x, y: pad.t + ih + 20, 'text-anchor': 'middle',
      fill: 'var(--dim)', 'font-size': 10.5,
      'font-family': 'var(--font-mono)',
    });
    lt.textContent = y;
    svg.append(lt);
  });

  // Annotations: the record minima and maxima.
  annotations.forEach((a) => {
    const ms = t(a.date);
    if (ms < x0 || ms > x1) return;
    const row = data.find((d) => d.date === a.date);
    if (!row) return;
    const x = sx(ms), y = sy(row.extent_km2);
    svg.append(svgEl('line', {
      x1: x, x2: x, y1: y, y2: y - 26,
      stroke: a.color || 'var(--caution)', 'stroke-width': 1,
      'stroke-dasharray': '2 2',
    }));
    svg.append(svgEl('circle', {
      cx: x, cy: y, r: 3, fill: a.color || 'var(--caution)',
    }));
    const lt = svgEl('text', {
      x, y: y - 32, 'text-anchor': 'middle',
      fill: a.color || 'var(--caution)', 'font-size': 9.5,
      'font-family': 'var(--font-mono)', 'letter-spacing': '0.05em',
    });
    lt.textContent = a.label;
    svg.append(lt);
  });

  const yl = svgEl('text', {
    x: 13, y: pad.t + ih / 2, 'text-anchor': 'middle',
    fill: 'var(--dim)', 'font-size': 10,
    'font-family': 'var(--font-mono)', 'letter-spacing': '0.1em',
    transform: `rotate(-90 13 ${pad.t + ih / 2})`,
  });
  yl.textContent = 'EXTENT KM²';
  svg.append(yl);

  container.append(svg);
  return svg;
}

/* ==========================================================================
   Horizontal importance bars, for the drift model's permutation importance.
   ======================================================================== */
export function importanceBars(container, {
  rows, width = 560, rowH = 26,
  pad = { t: 8, r: 66, b: 8, l: 132 },
  color = 'var(--cyan)',
  label = '',
} = {}) {
  container.innerHTML = '';
  const height = pad.t + pad.b + rows.length * rowH;
  const svg = makeSvg(width, height, '', label
    || 'Bar chart of permutation feature importance for the drift residual model');
  const iw = width - pad.l - pad.r;
  const max = Math.max(...rows.map((r) => r.value)) || 1;

  rows.forEach((r, i) => {
    const y = pad.t + i * rowH + rowH / 2;
    const w = (r.value / max) * iw;
    const bar = svgEl('rect', {
      x: pad.l, y: y - 7, width: 0, height: 14, fill: color,
      opacity: 0.28 + 0.62 * (r.value / max), rx: 1,
    });
    svg.append(bar);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      bar.style.transition = `width 0.8s var(--ease-out) ${i * 45}ms`;
      bar.setAttribute('width', Math.max(1, w).toFixed(1));
    }));

    const lab = svgEl('text', {
      x: pad.l - 10, y: y + 4, 'text-anchor': 'end',
      fill: 'var(--ink)', 'font-size': 10.5,
      'font-family': 'var(--font-mono)',
    });
    lab.textContent = r.label;
    svg.append(lab);

    const val = svgEl('text', {
      x: pad.l + Math.max(1, w) + 8, y: y + 4,
      fill: 'var(--faint)', 'font-size': 10,
      'font-family': 'var(--font-mono)',
    });
    val.textContent = r.value.toFixed(4);
    svg.append(val);
  });

  container.append(svg);
  return svg;
}

/* ==========================================================================
   Sparkline: a compact series for stat cards.
   ======================================================================== */
export function sparkline(container, {
  values, width = 180, height = 44,
  color = 'var(--blue)', fill = true,
} = {}) {
  container.innerHTML = '';
  const svg = makeSvg(width, height);
  const lo = Math.min(...values), hi = Math.max(...values);
  const sx = (i) => (i / (values.length - 1 || 1)) * width;
  const sy = (v) => height - 3 - ((v - lo) / (hi - lo || 1)) * (height - 6);
  const d = values.map((v, i) =>
    `${i ? 'L' : 'M'}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');

  if (fill) {
    svg.append(svgEl('path', {
      d: `${d} L${width},${height} L0,${height} Z`,
      fill: color, opacity: 0.12,
    }));
  }
  svg.append(svgEl('path', {
    d, fill: 'none', stroke: color, 'stroke-width': 1.5,
    'stroke-linecap': 'round',
  }));
  container.append(svg);
  return svg;
}

/* ==========================================================================
   Ice concentration legend swatch strip.
   ======================================================================== */
export function iceLegend(container,
                          { width = 260, height = 10, compact = false } = {}) {
  container.innerHTML = '';
  const svg = makeSvg(width, height + 18, '',
    'Colour scale for sea-ice concentration, 0 to 100 percent');
  const defs = svgEl('defs');
  const gid = `iceLg${(iceLegend._n = (iceLegend._n || 0) + 1)}`;
  const grad = svgEl('linearGradient', { id: gid, x1: 0, y1: 0, x2: 1, y2: 0 });
  // Uses the ramp for the active theme, so the legend never disagrees with
  // the map it explains.
  iceStops().forEach(([o, [r, g, b]]) => {
    grad.append(svgEl('stop', {
      offset: `${o * 100}%`, 'stop-color': `rgb(${r},${g},${b})`,
    }));
  });
  defs.append(grad);
  svg.append(defs);
  svg.append(svgEl('rect', {
    x: 0, y: 0, width, height, fill: `url(#${gid})`, rx: 1,
  }));
  // `compact` keeps only the ends. On a chart overlay the intermediate ticks
  // collide with each other long before the ramp gets too small to read.
  (compact ? ['0', '100%'] : ['0', '15', '50', '85', '100%']).forEach((lab, i, arr) => {
    const x = (i / (arr.length - 1)) * width;
    const t = svgEl('text', {
      x, y: height + 13,
      'text-anchor': i === 0 ? 'start' : i === arr.length - 1 ? 'end' : 'middle',
      fill: 'var(--faint)', 'font-size': 9,
      'font-family': 'var(--font-mono)',
    });
    t.textContent = lab;
    svg.append(t);
  });
  container.append(svg);
  return svg;
}
