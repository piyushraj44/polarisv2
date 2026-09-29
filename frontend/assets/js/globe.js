/* ============================================================================
   POLARIS: Antarctic globe (Three.js)

   A scientific visualisation, not a decorative globe. Three things are real:

     1. Coastlines are Natural Earth 110m land polygons.
     2. The sea-ice field south of 39 S is the actual NSIDC-0051 concentration
        for a chosen date, resampled from the EPSG:3412 polar-stereographic
        grid into the equirectangular texture using the same projection maths
        the backend uses.
     3. Iceberg tracks are real observed positions from the BYU/NIC database.

   The camera is scroll-driven: it starts on the equator and settles into an
   oblique south-polar view, so the transition from "Earth" to "Antarctic
   operational theatre" is one continuous move rather than a cut.
   ========================================================================= */

import * as THREE from 'three';
import {
  GRID, getTheme, iceColor, lonLatToGrid, lonLatToVec3, clamp, lerp,
  smoothstep, prefersReducedMotion,
} from './lib.js?v=e7b34e10';

/* Ocean gradient and land fill per theme. The sphere is the one surface the
   CSS cannot reach, so the palette is mirrored here and re-applied whenever
   the theme changes. */
const SKIN = {
  dark: {
    ocean: ['#061020', '#08182c', '#061527', '#04101d'],
    land: '#2c4159', coast: '#557fa8', shelf: '#e8eff6',
    atmosphere: 0x4ea8ff, emissive: 0x0a1524, emissiveI: 0.72,
    ambient: 0x33465f, ambientI: 1.9, stars: true,
  },
  light: {
    ocean: ['#cddff0', '#bcd4ea', '#c6dbee', '#d6e6f4'],
    land: '#aebccc', coast: '#7d92a8', shelf: '#ffffff',
    atmosphere: 0x2f7fd0, emissive: 0x9fb8d0, emissiveI: 0.30,
    ambient: 0xdbe6f2, ambientI: 2.5, stars: false,
  },
};
const skin = () => SKIN[getTheme()] || SKIN.dark;

const TEX_W = 4096;
const TEX_H = 2048;
// Equirectangular v where lat = -39 (the northern limit of the NSIDC grid).
const ICE_BAND_V0 = (90 - -39) / 180;

export class AntarcticGlobe {
  constructor(canvas, { onReady } = {}) {
    this.canvas = canvas;
    this.onReady = onReady;
    this.progress = 0;      // 0 = equatorial establishing shot, 1 = polar
    this.spin = 0;
    this.running = false;
    this.disposed = false;
    this.reduced = prefersReducedMotion();
    this._trackGroups = [];
  }

  async init({ land, hemisphere, iceKey = 'september_maximum', tracks = null }) {
    const { canvas } = this;
    this.hemisphere = hemisphere;
    this.land = land;

    this.renderer = new THREE.WebGLRenderer({
      canvas, antialias: true, alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x000000, 0);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(34, 1, 0.1, 100);
    this.camera.position.set(0, 0, 3.5);

    this.world = new THREE.Group();
    this.scene.add(this.world);

    // ------------------------------------------------------------- texture
    this.texCanvas = document.createElement('canvas');
    this.texCanvas.width = TEX_W;
    this.texCanvas.height = TEX_H;
    this.texCtx = this.texCanvas.getContext('2d', { willReadFrequently: true });
    this._initialIceKey = iceKey;
    this._iceKey = iceKey;
    this._paintBase();
    this._paintIce(iceKey);

    this.texture = new THREE.CanvasTexture(this.texCanvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = Math.min(
      8, this.renderer.capabilities.getMaxAnisotropy());

    // --------------------------------------------------------------- earth
    const sphere = new THREE.SphereGeometry(1, 128, 96);
    this.earth = new THREE.Mesh(sphere, new THREE.MeshStandardMaterial({
      map: this.texture,
      roughness: 0.92,
      metalness: 0.02,
      emissive: new THREE.Color(skin().emissive),
      emissiveIntensity: skin().emissiveI,
    }));
    this.world.add(this.earth);

    // ---------------------------------------------------------- atmosphere
    // Fresnel rim light. Sells depth far better than a flat glow sprite.
    this.atmosphere = new THREE.Mesh(
      new THREE.SphereGeometry(1.028, 96, 72),
      new THREE.ShaderMaterial({
        transparent: true,
        blending: THREE.AdditiveBlending,
        side: THREE.BackSide,
        depthWrite: false,
        uniforms: {
          uColor: { value: new THREE.Color(skin().atmosphere) },
          uIntensity: { value: 0.9 },
        },
        vertexShader: `
          varying vec3 vNormal;
          varying vec3 vView;
          void main() {
            vNormal = normalize(normalMatrix * normal);
            vec4 mv = modelViewMatrix * vec4(position, 1.0);
            vView = normalize(-mv.xyz);
            gl_Position = projectionMatrix * mv;
          }`,
        fragmentShader: `
          uniform vec3 uColor;
          uniform float uIntensity;
          varying vec3 vNormal;
          varying vec3 vView;
          void main() {
            float rim = 1.0 - abs(dot(vNormal, vView));
            float a = pow(rim, 2.6) * uIntensity;
            gl_FragColor = vec4(uColor, a);
          }`,
      }));
    this.world.add(this.atmosphere);

    // ----------------------------------------------------------- graticule
    this.world.add(this._buildGraticule());

    // ------------------------------------------------------------ lighting
    this.ambient = new THREE.AmbientLight(skin().ambient, skin().ambientI);
    this.scene.add(this.ambient);
    // Key light biased strongly toward +Z, i.e. the hemisphere facing the
    // camera. The globe rotates through 1.42 rad during the hero, so a light
    // placed off to one side leaves the visible face in shadow at one end of
    // the move or the other; this keeps both the equatorial establishing shot
    // and the final polar view lit.
    this.sun = new THREE.DirectionalLight(0xdce9f7, 2.4);
    this.sun.position.set(0.9, -0.55, 2.7);
    this.scene.add(this.sun);
    const rim = new THREE.DirectionalLight(0x2f6ea8, 0.85);
    rim.position.set(2.5, 1.0, -1.8);
    this.scene.add(rim);

    // --------------------------------------------------------------- stars
    this.scene.add(this._buildStars());
    this.stars.visible = skin().stars;

    // -------------------------------------------------------- berg tracks
    if (tracks) this.setTracks(tracks);

    this._resize();
    this._bind();
    this.running = true;
    this._loop();
    if (this.onReady) this.onReady();
    return this;
  }

  /* ------------------------------------------------------------- texture -- */
  _paintBase() {
    const ctx = this.texCtx;

    // Ocean: a slight meridional gradient so the sphere is not flat.
    const sk = skin();
    const g = ctx.createLinearGradient(0, 0, 0, TEX_H);
    g.addColorStop(0.00, sk.ocean[0]);
    g.addColorStop(0.45, sk.ocean[1]);
    g.addColorStop(0.72, sk.ocean[2]);
    g.addColorStop(1.00, sk.ocean[3]);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, TEX_W, TEX_H);

    if (!this.land) return;

    // Land polygons, drawn in equirectangular pixel space.
    ctx.fillStyle = sk.land;
    ctx.strokeStyle = sk.coast;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = 'round';

    const toPx = (lon, lat) => [
      ((lon + 180) / 360) * TEX_W,
      ((90 - lat) / 180) * TEX_H,
    ];

    for (const feat of this.land.features || []) {
      const geom = feat.geometry;
      if (!geom) continue;
      const polys = geom.type === 'Polygon' ? [geom.coordinates]
        : geom.type === 'MultiPolygon' ? geom.coordinates : [];
      for (const poly of polys) {
        ctx.beginPath();
        for (const ring of poly) {
          ring.forEach(([lon, lat], i) => {
            const [x, y] = toPx(lon, lat);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          });
          ctx.closePath();
        }
        ctx.fill();
        ctx.stroke();
      }
    }
  }

  /**
   * Paint the real sea-ice concentration field into the southern band.
   * Only pixels south of 39 S are touched, which keeps this to roughly a
   * quarter of the texture and well inside a frame budget.
   */
  _paintIce(key) {
    const hemi = this.hemisphere;
    if (!hemi || !hemi.fields || !hemi.fields[key]) return;
    const field = hemi.fields[key].values;
    const land = hemi.land_mask;
    const stride = hemi.stride || 4;
    const ctx = this.texCtx;

    const hex = skin().shelf;
    const shelf = [parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16),
                   parseInt(hex.slice(5, 7), 16)];
    const y0 = Math.floor(ICE_BAND_V0 * TEX_H);
    const bandH = TEX_H - y0;
    const img = ctx.getImageData(0, y0, TEX_W, bandH);
    const px = img.data;

    for (let j = 0; j < bandH; j++) {
      const lat = 90 - ((y0 + j) / TEX_H) * 180;
      for (let i = 0; i < TEX_W; i++) {
        const lon = (i / TEX_W) * 360 - 180;
        const { row, col } = lonLatToGrid(lon, lat);
        if (row < 0 || row >= GRID.ny || col < 0 || col >= GRID.nx) continue;

        const r = Math.floor(row / stride);
        const c = Math.floor(col / stride);
        const rowArr = field[r];
        if (!rowArr) continue;

        const o = (j * TEX_W + i) * 4;

        // Land / ice shelf: opaque continent, no ice colour.
        if (land && land[r] && land[r][c] === 1) {
          px[o] = shelf[0]; px[o + 1] = shelf[1]; px[o + 2] = shelf[2];
          continue;
        }
        const sic = rowArr[c];
        if (sic === null || sic === undefined) continue;
        if (sic < 0.06) continue;   // leave open water as the ocean gradient

        const [cr, cg, cb] = iceColor(sic);
        // Feather the ice edge so the marginal zone looks like a transition
        // rather than a hard threshold.
        const a = clamp((sic - 0.05) / 0.22, 0, 1);
        px[o]     = Math.round(px[o]     * (1 - a) + cr * a);
        px[o + 1] = Math.round(px[o + 1] * (1 - a) + cg * a);
        px[o + 2] = Math.round(px[o + 2] * (1 - a) + cb * a);
      }
    }
    ctx.putImageData(img, 0, y0);
    if (this.texture) this.texture.needsUpdate = true;
  }

  /** Swap the ice field to another date, e.g. minimum vs maximum extent. */
  setIceField(key) {
    if (this._iceKey === key) return;
    this._iceKey = key;
    this._paintBase();
    this._paintIce(key);
  }

  /** Repaint the sphere for the active theme. Called on a theme toggle. */
  applyTheme() {
    const sk = skin();
    this._paintBase();
    this._paintIce(this._iceKey || this._initialIceKey);
    if (this.earth) {
      this.earth.material.emissive = new THREE.Color(sk.emissive);
      this.earth.material.emissiveIntensity = sk.emissiveI;
      this.earth.material.needsUpdate = true;
    }
    if (this.atmosphere) {
      this.atmosphere.material.uniforms.uColor.value = new THREE.Color(sk.atmosphere);
    }
    if (this.ambient) {
      this.ambient.color = new THREE.Color(sk.ambient);
      this.ambient.intensity = sk.ambientI;
    }
    if (this.stars) this.stars.visible = sk.stars;
    if (this.texture) this.texture.needsUpdate = true;
  }

  /* ------------------------------------------------------------ overlays -- */
  _buildGraticule() {
    const group = new THREE.Group();
    const mat = new THREE.LineBasicMaterial({
      color: 0x3d5877, transparent: true, opacity: 0.2,
    });
    const matKey = new THREE.LineBasicMaterial({
      color: 0x4ea8ff, transparent: true, opacity: 0.3,
    });
    const R = 1.002;

    // Parallels every 15 degrees; 60 S and the Antarctic Circle emphasised.
    for (let lat = -75; lat <= 75; lat += 15) {
      const pts = [];
      for (let lon = -180; lon <= 180; lon += 2) {
        const v = lonLatToVec3(lon, lat, R);
        pts.push(new THREE.Vector3(v.x, v.y, v.z));
      }
      const key = lat === -60 || lat === -75;
      group.add(new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts), key ? matKey : mat));
    }
    // The Antarctic Circle, 66.56 S, the boundary of the operating theatre.
    {
      const pts = [];
      for (let lon = -180; lon <= 180; lon += 2) {
        const v = lonLatToVec3(lon, -66.56, R);
        pts.push(new THREE.Vector3(v.x, v.y, v.z));
      }
      group.add(new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({
          color: 0x5fe3d0, transparent: true, opacity: 0.4,
        })));
    }
    // Meridians every 30 degrees.
    for (let lon = -180; lon < 180; lon += 30) {
      const pts = [];
      for (let lat = -88; lat <= 88; lat += 2) {
        const v = lonLatToVec3(lon, lat, R);
        pts.push(new THREE.Vector3(v.x, v.y, v.z));
      }
      group.add(new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts), mat));
    }
    this.graticule = group;
    return group;
  }

  _buildStars() {
    const n = 2600;
    const pos = new Float32Array(n * 3);
    const size = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      // Uniform on a shell, pushed well outside the globe.
      const u = Math.random() * 2 - 1;
      const th = Math.random() * Math.PI * 2;
      const s = Math.sqrt(1 - u * u);
      const r = 22 + Math.random() * 26;
      pos[i * 3] = r * s * Math.cos(th);
      pos[i * 3 + 1] = r * u;
      pos[i * 3 + 2] = r * s * Math.sin(th);
      size[i] = Math.random() < 0.08 ? 0.16 : 0.06 + Math.random() * 0.05;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('aSize', new THREE.BufferAttribute(size, 1));

    this.stars = new THREE.Points(geo, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: { uPixelRatio: { value: this.renderer.getPixelRatio() } },
      vertexShader: `
        attribute float aSize;
        uniform float uPixelRatio;
        varying float vA;
        void main() {
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mv;
          gl_PointSize = aSize * 90.0 * uPixelRatio / -mv.z;
          vA = clamp(aSize * 5.0, 0.25, 1.0);
        }`,
      fragmentShader: `
        varying float vA;
        void main() {
          vec2 d = gl_PointCoord - vec2(0.5);
          float r = length(d);
          if (r > 0.5) discard;
          float a = smoothstep(0.5, 0.0, r) * vA;
          gl_FragColor = vec4(0.83, 0.90, 1.0, a);
        }`,
    }));
    return this.stars;
  }

  /** Draw real iceberg tracks as glowing arcs just above the surface. */
  setTracks(tracks) {
    this._trackGroups.forEach((g) => {
      this.world.remove(g);
      g.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
    });
    this._trackGroups = [];

    const group = new THREE.Group();
    const entries = Object.entries(tracks).slice(0, 22);
    for (const [, track] of entries) {
      const n = track.lat.length;
      if (n < 4) continue;
      const pts = [];
      for (let i = 0; i < n; i++) {
        const v = lonLatToVec3(track.lon[i], track.lat[i], 1.006);
        pts.push(new THREE.Vector3(v.x, v.y, v.z));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      group.add(new THREE.Line(geo, new THREE.LineBasicMaterial({
        color: 0x5fe3d0, transparent: true, opacity: 0.0,
      })));
    }
    this.trackGroup = group;
    this.world.add(group);
    this._trackGroups.push(group);
  }

  /* -------------------------------------------------------------- runtime -- */
  _bind() {
    this._onResize = () => this._resize();
    window.addEventListener('resize', this._onResize, { passive: true });

    // Pause when off-screen. A 60fps WebGL loop behind six sections of text
    // is pure waste and shows up as jank elsewhere on the page.
    if ('IntersectionObserver' in window) {
      this._io = new IntersectionObserver((entries) => {
        this.running = entries[0].isIntersecting;
        if (this.running) this._loop();
      }, { threshold: 0.01 });
      this._io.observe(this.canvas);
    }
    document.addEventListener('visibilitychange', () => {
      this.running = !document.hidden && this.running;
      if (this.running) this._loop();
    });
  }

  _resize() {
    const parent = this.canvas.parentElement || this.canvas;
    const w = parent.clientWidth || window.innerWidth;
    const h = parent.clientHeight || window.innerHeight;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // Widen the field of view on narrow screens so the globe still fits.
    this.camera.fov = w < 760 ? 46 : 34;
    // Only bias the globe sideways when there is room for copy beside it.
    this.offsetBias = w < 1100 ? 0 : 0.62;
    this.camera.updateProjectionMatrix();
  }

  /** Drive the camera from the hero scroll progress, 0 to 1. */
  setProgress(p) { this.progress = clamp(p, 0, 1); }

  _loop() {
    if (this.disposed || !this.running) return;
    this._raf = requestAnimationFrame(() => this._loop());

    const p = smoothstep(this.progress);
    if (!this.reduced) this.spin += 0.0007;

    // Establishing shot on the equator, settling into an oblique polar view.
    this.world.rotation.x = lerp(0, -1.42, p);
    this.world.rotation.y = this.spin + lerp(0, 2.1, p);
    this.world.rotation.z = lerp(0, 0.22, p);

    // Distance is set so the sphere reads as an object in space rather than
    // filling the frame: at d=5.8 with a 34 deg field of view it covers about
    // 58% of the viewport height, closing to ~85% as we settle on the pole.
    this.camera.position.z = lerp(5.8, 3.35, p);
    this.camera.position.y = lerp(0.10, 0.0, p);

    // Hold the globe right of centre while the left-aligned copy is on
    // screen, then bring it back to centre for the wordmark beat.
    const bias = this.offsetBias ?? 0;
    this.world.position.x = bias * (1 - smoothstep(clamp((p - 0.5) / 0.45, 0, 1)));
    this.camera.lookAt(this.world.position.x * 0.35, 0, 0);

    // Atmosphere brightens as we close in; tracks fade in with the polar view.
    this.atmosphere.material.uniforms.uIntensity.value = lerp(0.85, 1.5, p);
    if (this.trackGroup) {
      const a = clamp((p - 0.42) / 0.42, 0, 1);
      this.trackGroup.children.forEach((line) => {
        line.material.opacity = a * 0.62;
      });
    }
    if (this.graticule) {
      this.graticule.children.forEach((line) => {
        line.material.opacity = Math.max(0.08, line.material.opacity);
      });
    }
    if (this.stars) this.stars.rotation.y = this.spin * 0.18;

    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    this.disposed = true;
    this.running = false;
    cancelAnimationFrame(this._raf);
    window.removeEventListener('resize', this._onResize);
    this._io?.disconnect();
    this.scene?.traverse((o) => {
      o.geometry?.dispose();
      if (Array.isArray(o.material)) o.material.forEach((m) => m.dispose());
      else o.material?.dispose();
    });
    this.texture?.dispose();
    this.renderer?.dispose();
  }
}

/** WebGL availability probe, so we can fall back rather than show a blank box. */
export function webglAvailable() {
  try {
    const c = document.createElement('canvas');
    return !!(window.WebGLRenderingContext &&
      (c.getContext('webgl2') || c.getContext('webgl')));
  } catch { return false; }
}
