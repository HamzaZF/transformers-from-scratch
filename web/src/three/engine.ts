// Three.js renderer for a SceneSpec. No React in here: the wrapper component
// creates one engine per canvas and pushes spec / step / highlight changes in.
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Line2 } from 'three/examples/jsm/lines/Line2.js';
import { LineGeometry } from 'three/examples/jsm/lines/LineGeometry.js';
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
import { CSS2DObject, CSS2DRenderer } from 'three/examples/jsm/renderers/CSS2DRenderer.js';
import { exact } from '../lib/format';
import {
  BAR_MAX, type CellRef, type HoverInfo, type LinkSpec, type NoteSpec, type SceneSpec, type SheetSpec,
  barSize, cellXZ, footprint, frameAt, linkVisible, posAt, sheetMaxAbs,
} from './spec';

const BAR_MIN = 0.035;
const DIM = 0.66; // how far non-focused sheets fade toward the background
const ARC_SEGMENTS = 24;

interface Theme {
  neg: THREE.Color; pos: THREE.Color; seq: THREE.Color; mid: THREE.Color; bg: THREE.Color;
  ink: THREE.Color; ink3: THREE.Color; plate: THREE.Color; q: THREE.Color; k: THREE.Color; v: THREE.Color;
}

function readTheme(): Theme {
  const cs = getComputedStyle(document.documentElement);
  const triplet = (name: string) => {
    const [r, g, b] = cs.getPropertyValue(name).split(',').map((s) => parseFloat(s) / 255);
    return new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
  };
  const hex = (name: string) => new THREE.Color(cs.getPropertyValue(name).trim());
  return {
    neg: triplet('--neg'), pos: triplet('--pos'), seq: triplet('--seq'), mid: hex('--mid'), bg: hex('--surface-2'),
    ink: hex('--ink'), ink3: hex('--ink-3'), plate: hex('--surface-3'), q: hex('--q'), k: hex('--k'), v: hex('--v'),
  };
}

interface SheetRT {
  spec: SheetSpec;
  rows: number;
  cols: number;
  group: THREE.Group;
  mesh: THREE.InstancedMesh;
  plate: THREE.Mesh;
  rowBox: THREE.LineSegments;
  label: CSS2DObject;
  labelEl: HTMLDivElement;
  rowLabelObjs: CSS2DObject[];
  values: number[][];
  frameLabel: string;
  curH: Float32Array; tgtH: Float32Array;
  curC: Float32Array; tgtC: Float32Array;
  appear: number; tgtAppear: number;
  tgtPos: THREE.Vector3;
  focused: boolean;
  active: number; // seconds of animation left
}

interface LinkRT {
  spec: LinkSpec;
  line: Line2;
  mat: LineMaterial;
  key: string;
}

interface NoteRT {
  spec: NoteSpec;
  obj: CSS2DObject;
}

export class SheetEngine {
  private renderer: THREE.WebGLRenderer;
  private labels: CSS2DRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(38, 1, 0.1, 400);
  private controls: OrbitControls;
  private box = new THREE.BoxGeometry(1, 1, 1);
  private edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1));
  private sheets = new Map<string, SheetRT>();
  private links: LinkRT[] = [];
  private notes: NoteRT[] = [];
  private spec: SceneSpec | null = null;
  private structure = '';
  private step = 0;
  private theme = readTheme();
  private focusPoint = new THREE.Vector3();
  private distGoal: number | null = null; // camera distance to ease toward after a step change
  private highlight: CellRef | null = null;
  private hover: HoverInfo | null = null;
  private selectedRow: number | null = null;
  private tip: HTMLDivElement;
  private raf = 0;
  private last = 0;
  private onScreen = true;
  private pointer: { x: number; y: number } | null = null;
  private pointerDirty = false;
  private resizeObs: ResizeObserver;
  private viewObs: IntersectionObserver;
  private reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  private disposed = false;

  constructor(private container: HTMLElement, private onHover?: (h: HoverInfo | null) => void) {
    // Throws when WebGL is unavailable; the React wrapper then shows the 2D fallback.
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);

    this.labels = new CSS2DRenderer();
    this.labels.domElement.className = 'scene-labels';
    container.appendChild(this.labels.domElement);

    this.tip = document.createElement('div');
    this.tip.className = 'scene-tip';
    this.tip.style.display = 'none';
    container.appendChild(this.tip);

    this.scene.add(new THREE.AmbientLight(0xffffff, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(-4, 10, 6);
    this.scene.add(sun);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 120;

    const el = this.renderer.domElement;
    el.addEventListener('pointermove', this.onPointerMove);
    el.addEventListener('pointerleave', this.onPointerLeave);

    this.resizeObs = new ResizeObserver(() => this.resize());
    this.resizeObs.observe(container);
    this.viewObs = new IntersectionObserver((entries) => {
      this.onScreen = entries[0]?.isIntersecting ?? true;
    });
    this.viewObs.observe(container);
    this.resize();
    this.applyTheme();
    this.raf = requestAnimationFrame(this.tick);
  }

  // ------------------------------------------------------------ public ---

  setSpec(spec: SceneSpec, step: number): void {
    const structure = JSON.stringify([
      spec.sheets.map((s) => [s.id, s.frames[0].values.length, s.frames[0].values[0].length, s.layout, s.cell, s.colCell, s.accent, s.labelSide, s.showRowLabels, s.rowLabels]),
      spec.links.map((l) => [l.from, l.to, l.fromRow, l.toRow, l.kind, l.fromEdge, l.toEdge]),
      (spec.notes ?? []).map((n) => [n.text, n.pos]),
    ]);
    const rebuild = structure !== this.structure;
    this.spec = spec;
    this.step = step;
    if (rebuild) {
      this.structure = structure;
      this.build();
    } else {
      for (const s of spec.sheets) this.sheets.get(s.id)!.spec = s;
      this.links.forEach((l, i) => (l.spec = spec.links[i]));
    }
    this.retarget(rebuild);
    if (rebuild) this.resetCamera();
  }

  setStep(step: number): void {
    if (step === this.step || !this.spec) return;
    this.step = step;
    this.retarget(false);
    // re-frame for the new step (a later manual zoom by the reader is left alone)
    this.distGoal = this.baseDistance() * (this.spec.zoom?.[step] ?? 1);
  }

  setHighlight(h: CellRef | null): void {
    this.highlight = h;
    for (const s of this.sheets.values()) this.computeTargets(s);
  }

  setSelectedRow(row: number | null): void {
    this.selectedRow = row;
    this.updateLinkStyles();
    for (const s of this.sheets.values()) s.active = Math.max(s.active, 0.2);
  }

  refreshTheme(): void {
    this.theme = readTheme();
    this.applyTheme();
    for (const s of this.sheets.values()) this.computeTargets(s);
    this.updateLinkStyles();
  }

  resetCamera(): void {
    if (!this.spec) return;
    this.computeFocusPoint();
    const zoom = this.spec.zoom?.[this.step] ?? 1;
    this.controls.target.copy(this.focusPoint);
    this.camera.position.copy(this.focusPoint).add(new THREE.Vector3(...this.spec.cameraOffset).multiplyScalar(zoom));
    this.distGoal = null;
    this.controls.update();
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObs.disconnect();
    this.viewObs.disconnect();
    const el = this.renderer.domElement;
    el.removeEventListener('pointermove', this.onPointerMove);
    el.removeEventListener('pointerleave', this.onPointerLeave);
    this.clear();
    this.controls.dispose();
    this.box.dispose();
    this.edges.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    el.remove();
    this.labels.domElement.remove();
    this.tip.remove();
  }

  // ------------------------------------------------------------- build ---

  private clear(): void {
    for (const s of this.sheets.values()) {
      this.scene.remove(s.group);
      (s.mesh.material as THREE.Material).dispose();
      s.mesh.dispose();
      s.plate.geometry.dispose();
      (s.plate.material as THREE.Material).dispose();
      (s.rowBox.material as THREE.Material).dispose();
      s.labelEl.remove();
      for (const o of s.rowLabelObjs) o.element.remove();
    }
    for (const l of this.links) {
      this.scene.remove(l.line);
      l.line.geometry.dispose();
      l.mat.dispose();
    }
    for (const n of this.notes) {
      this.scene.remove(n.obj);
      n.obj.element.remove();
    }
    this.sheets.clear();
    this.links = [];
    this.notes = [];
  }

  private build(): void {
    this.clear();
    const spec = this.spec!;
    for (const s of spec.sheets) {
      const rows = s.frames[0].values.length;
      const cols = s.frames[0].values[0].length;
      const n = rows * cols;
      const group = new THREE.Group();
      const mesh = new THREE.InstancedMesh(this.box, new THREE.MeshLambertMaterial({ color: 0xffffff }), n);
      mesh.frustumCulled = false;
      mesh.userData.sheet = s.id;
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      mesh.setColorAt(0, new THREE.Color(1, 1, 1));
      const [w, d] = footprint(s, rows, cols);
      const plate = new THREE.Mesh(new THREE.BoxGeometry(w + 0.16, 0.05, d + 0.16), new THREE.MeshLambertMaterial({ color: 0xffffff }));
      plate.position.y = -0.03;
      const rowBox = new THREE.LineSegments(this.edges, new THREE.LineBasicMaterial({ color: 0x000000 }));
      rowBox.visible = false;

      const labelEl = document.createElement('div');
      labelEl.className = 'scene-label';
      const label = new CSS2DObject(labelEl);
      const side = s.labelSide ?? 'left';
      if (side === 'left') {
        label.position.set(-w / 2 - 0.25, 0.2, 0);
        label.center.set(1, 0.5);
      } else if (side === 'right') {
        label.position.set(w / 2 + 0.25, 0.2, 0);
        label.center.set(0, 0.5);
      } else {
        label.position.set(0, BAR_MAX + 0.45, -d / 2);
        label.center.set(0.5, 1);
      }
      group.add(mesh, plate, rowBox, label);
      const rowLabelObjs: CSS2DObject[] = [];
      if (s.showRowLabels && s.rowLabels) {
        const sign = s.showRowLabels === 'left' ? -1 : 1;
        s.rowLabels.forEach((text, r) => {
          const el = document.createElement('div');
          el.className = 'scene-label rowlab';
          el.textContent = text;
          const obj = new CSS2DObject(el);
          const [x, z] = cellXZ(s, rows, cols, r, (cols - 1) / 2);
          if (s.layout === 'rowsZ') {
            obj.position.set(sign * (w / 2 + 0.2), 0.1, z);
            obj.center.set(sign < 0 ? 1 : 0, 0.5);
          } else {
            obj.position.set(x, 0.1, d / 2 + 0.2);
            obj.center.set(0.5, 0);
          }
          obj.visible = false;
          group.add(obj);
          rowLabelObjs.push(obj);
        });
      }
      group.visible = false;
      this.scene.add(group);
      this.sheets.set(s.id, {
        spec: s, rows, cols, group, mesh, plate, rowBox, label, labelEl, rowLabelObjs, values: s.frames[0].values, frameLabel: s.label,
        curH: new Float32Array(n), tgtH: new Float32Array(n), curC: new Float32Array(n * 3), tgtC: new Float32Array(n * 3),
        appear: 0, tgtAppear: 0, tgtPos: new THREE.Vector3(), focused: false, active: 0,
      });
    }
    for (const l of spec.links) {
      const geo = new LineGeometry();
      geo.setPositions(new Array((ARC_SEGMENTS + 1) * 3).fill(0));
      const mat = new LineMaterial({ color: 0xffffff, linewidth: 2, transparent: true, opacity: 0.6, depthWrite: false });
      const line = new Line2(geo, mat);
      line.frustumCulled = false;
      line.visible = false;
      this.scene.add(line);
      this.links.push({ spec: l, line, mat, key: '' });
    }
    for (const n of spec.notes ?? []) {
      const el = document.createElement('div');
      el.className = 'scene-label';
      el.textContent = n.text;
      const obj = new CSS2DObject(el);
      obj.position.set(...n.pos);
      this.scene.add(obj);
      this.notes.push({ spec: n, obj });
    }
    this.applyTheme();
    this.resize();
  }

  private applyTheme(): void {
    this.scene.background = this.theme.bg;
    for (const s of this.sheets.values()) {
      const accent = s.spec.accent && s.spec.accent !== 'none' ? this.theme[s.spec.accent] : this.theme.plate;
      (s.plate.material as THREE.MeshLambertMaterial).color.copy(accent);
      (s.rowBox.material as THREE.LineBasicMaterial).color.copy(this.theme.ink);
    }
  }

  // ----------------------------------------------------------- targets ---

  /** Recompute what every sheet and link should look like at the current step. */
  private retarget(immediate: boolean): void {
    const spec = this.spec!;
    const focus = spec.focus[Math.min(this.step, spec.focus.length - 1)] ?? [];
    for (const s of this.sheets.values()) {
      const frame = frameAt(s.spec, this.step);
      s.tgtAppear = frame ? 1 : 0;
      s.focused = focus.includes(s.spec.id);
      if (frame) {
        s.values = frame.values;
        s.frameLabel = frame.label ?? s.spec.label;
        const shape = frame.shape ?? s.spec.shape;
        s.labelEl.textContent = s.frameLabel;
        if (shape) {
          const sp = document.createElement('span');
          sp.className = 'shape';
          sp.textContent = shape;
          s.labelEl.appendChild(sp);
        }
      }
      // labels only on the sheets in focus (hovering any bar names its sheet); token labels
      // only when the camera is close enough for them not to pile up
      s.label.visible = s.focused && s.frameLabel.trim().length > 0;
      const close = (spec.zoom?.[this.step] ?? 1) <= 1.25;
      for (const o of s.rowLabelObjs) o.visible = s.focused && close;
      s.tgtPos.set(...posAt(s.spec, this.step));
      this.computeTargets(s);
      if (immediate || this.reducedMotion) {
        s.appear = s.tgtAppear;
        s.group.position.copy(s.tgtPos);
        s.curH.set(s.tgtH);
        s.curC.set(s.tgtC);
      }
    }
    for (const n of this.notes) {
      n.obj.visible = n.spec.at <= this.step && (n.spec.until === undefined || this.step <= n.spec.until);
    }
    this.updateLinkStyles();
    this.computeFocusPoint();
    this.hover = null;
    this.tip.style.display = 'none';
  }

  private baseDistance(): number {
    return new THREE.Vector3(...this.spec!.cameraOffset).length();
  }

  private computeTargets(s: SheetRT): void {
    const frame = frameAt(s.spec, this.step);
    const values = frame?.values ?? s.values;
    const scale = frame?.scale ?? s.spec.scale ?? 'diverging';
    const mx = sheetMaxAbs(values);
    const t = this.theme;
    const c = new THREE.Color();
    const dim = s.focused ? 0 : DIM;
    for (let r = 0; r < s.rows; r++) {
      for (let col = 0; col < s.cols; col++) {
        const i = r * s.cols + col;
        const v = values[r]?.[col] ?? 0;
        let h = BAR_MIN;
        if (!Number.isFinite(v)) {
          c.copy(t.plate);
        } else if (scale === 'weights') {
          const w = Math.min(1, Math.max(0, v));
          h += w * BAR_MAX;
          c.copy(t.mid).lerp(t.seq, Math.pow(w, 0.6));
        } else {
          const a = Math.min(1, Math.abs(v) / mx);
          h += a * BAR_MAX;
          c.copy(t.mid).lerp(v < 0 ? t.neg : t.pos, Math.pow(a, 0.75));
        }
        if (dim) c.lerp(t.bg, dim);
        const hl = (this.highlight && this.highlight.sheet === s.spec.id && this.highlight.r === r && this.highlight.c === col)
          || (this.hover && this.hover.sheet === s.spec.id && this.hover.r === r && this.hover.c === col);
        if (hl) c.copy(t.ink);
        s.tgtH[i] = h;
        s.tgtC[i * 3] = c.r;
        s.tgtC[i * 3 + 1] = c.g;
        s.tgtC[i * 3 + 2] = c.b;
      }
    }
    s.active = 1.1;
  }

  private computeFocusPoint(): void {
    const spec = this.spec!;
    const focus = spec.focus[Math.min(this.step, spec.focus.length - 1)] ?? [];
    const p = new THREE.Vector3();
    let n = 0;
    for (const id of focus) {
      const s = this.sheets.get(id);
      if (s) {
        p.add(s.tgtPos);
        n++;
      }
    }
    if (n) this.focusPoint.copy(p.multiplyScalar(1 / n));
  }

  private updateLinkStyles(): void {
    const t = this.theme;
    for (const l of this.links) {
      const s = l.spec;
      const from = this.sheets.get(s.from);
      const to = this.sheets.get(s.to);
      let show = linkVisible(s, this.step) && !!from && !!to && from.tgtAppear > 0 && to.tgtAppear > 0;
      if (s.kind === 'attn') {
        const w = s.weight ?? 0;
        if (this.selectedRow !== null && s.toRow !== this.selectedRow) show = false;
        if (w < 0.02) show = false;
        const solo = this.selectedRow !== null;
        l.mat.color.copy(t.seq);
        l.mat.opacity = Math.min(1, (solo ? 0.25 : 0.12) + (solo ? 0.75 : 0.6) * w);
        l.mat.linewidth = 1 + (solo ? 4 : 2.5) * w;
      } else {
        l.mat.color.copy(t.ink3);
        l.mat.opacity = 0.55;
        l.mat.linewidth = 1.5;
      }
      l.line.visible = show;
      l.key = '';
    }
  }

  // -------------------------------------------------------------- loop ---

  private tick = (now: number): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.tick);
    const dt = Math.min(0.05, (now - this.last) / 1000 || 0.016);
    this.last = now;
    if (!this.onScreen || document.hidden) return;
    const a = 1 - Math.exp(-dt * 9);
    const m = new THREE.Matrix4();
    const c = new THREE.Color();

    for (const s of this.sheets.values()) {
      if (s.active <= 0) continue;
      s.active -= dt;
      const snap = s.active <= 0;
      s.appear = snap ? s.tgtAppear : s.appear + (s.tgtAppear - s.appear) * a;
      if (snap) s.group.position.copy(s.tgtPos);
      else s.group.position.lerp(s.tgtPos, a);
      s.group.visible = s.appear > 0.01;
      if (!s.group.visible) continue;
      const [barX, barZ] = barSize(s.spec);
      for (let r = 0; r < s.rows; r++) {
        for (let col = 0; col < s.cols; col++) {
          const i = r * s.cols + col;
          s.curH[i] = snap ? s.tgtH[i] : s.curH[i] + (s.tgtH[i] - s.curH[i]) * a;
          for (let k = 0; k < 3; k++) {
            const j = i * 3 + k;
            s.curC[j] = snap ? s.tgtC[j] : s.curC[j] + (s.tgtC[j] - s.curC[j]) * a;
          }
          const h = Math.max(0.001, s.curH[i] * s.appear);
          const [x, z] = cellXZ(s.spec, s.rows, s.cols, r, col);
          m.makeScale(barX, h, barZ);
          m.setPosition(x, h / 2, z);
          s.mesh.setMatrixAt(i, m);
          s.mesh.setColorAt(i, c.setRGB(s.curC[i * 3], s.curC[i * 3 + 1], s.curC[i * 3 + 2]));
        }
      }
      s.mesh.instanceMatrix.needsUpdate = true;
      if (s.mesh.instanceColor) s.mesh.instanceColor.needsUpdate = true;
      s.mesh.boundingSphere = null;
      s.plate.scale.setScalar(Math.max(0.001, s.appear));
      this.placeRowBox(s);
    }

    this.updateLinkGeometry();

    // camera glides so that the focused sheets stay centred, preserving the user's orbit
    const delta = this.focusPoint.clone().sub(this.controls.target);
    if (delta.lengthSq() > 1e-6) {
      delta.multiplyScalar(this.reducedMotion ? 1 : 1 - Math.exp(-dt * 4));
      this.controls.target.add(delta);
      this.camera.position.add(delta);
    }
    if (this.distGoal !== null) {
      const dir = this.camera.position.clone().sub(this.controls.target);
      const cur = dir.length();
      const next = this.reducedMotion ? this.distGoal : cur + (this.distGoal - cur) * (1 - Math.exp(-dt * 4));
      this.camera.position.copy(this.controls.target).addScaledVector(dir.normalize(), next);
      if (Math.abs(this.distGoal - next) < 0.03) this.distGoal = null;
    }
    this.controls.update();
    if (this.pointerDirty) this.pick();
    this.renderer.render(this.scene, this.camera);
    this.labels.render(this.scene, this.camera);
  };

  private placeRowBox(s: SheetRT): void {
    const row = this.selectedRow;
    const allowed = this.spec?.rowFocus?.[this.step];
    const show = row !== null && s.focused && row < s.rows && s.spec.rowLabels !== undefined && (!allowed || allowed.includes(s.spec.id));
    s.rowBox.visible = show;
    if (!show) return;
    const cell = s.spec.cell ?? 0.5;
    const [w, d] = footprint(s.spec, s.rows, s.cols);
    const [x, z] = cellXZ(s.spec, s.rows, s.cols, row!, (s.cols - 1) / 2);
    const h = BAR_MAX + 0.12;
    if (s.spec.layout === 'rowsZ') s.rowBox.scale.set(w + 0.06, h, cell);
    else s.rowBox.scale.set(cell, h, d + 0.06);
    s.rowBox.position.set(x, h / 2 - 0.02, z);
  }

  private anchor(s: SheetRT, row: number | undefined, edge: -1 | 1 | undefined, out: THREE.Vector3): THREE.Vector3 {
    out.copy(s.group.position);
    if (row !== undefined) {
      const [x, z] = cellXZ(s.spec, s.rows, s.cols, row, (s.cols - 1) / 2);
      out.x += x;
      out.z += z;
    }
    if (edge) {
      const [w, d] = footprint(s.spec, s.rows, s.cols);
      if (s.spec.layout === 'rowsZ') out.x = s.group.position.x + edge * (w / 2 + 0.12);
      else out.z = s.group.position.z + edge * (d / 2 + 0.12);
    }
    return out;
  }

  private updateLinkGeometry(): void {
    const p0 = new THREE.Vector3();
    const p1 = new THREE.Vector3();
    const ctrl = new THREE.Vector3();
    const pt = new THREE.Vector3();
    for (const l of this.links) {
      if (!l.line.visible) continue;
      const from = this.sheets.get(l.spec.from)!;
      const to = this.sheets.get(l.spec.to)!;
      this.anchor(from, l.spec.fromRow, l.spec.fromEdge, p0);
      this.anchor(to, l.spec.toRow, l.spec.toEdge, p1);
      if (l.spec.kind === 'attn' && !l.spec.fromEdge) {
        p0.y += BAR_MAX * 0.5;
        p1.y += 0.05;
      }
      const key = `${p0.x.toFixed(3)},${p0.y.toFixed(3)},${p0.z.toFixed(3)},${p1.x.toFixed(3)},${p1.y.toFixed(3)},${p1.z.toFixed(3)}`;
      if (key === l.key) continue;
      l.key = key;
      const bow = l.spec.bow ?? (l.spec.kind === 'attn' ? [0, 0, 1.6] : [0, 0, 0]);
      ctrl.copy(p0).add(p1).multiplyScalar(0.5).add(new THREE.Vector3(...bow));
      const pts: number[] = [];
      for (let i = 0; i <= ARC_SEGMENTS; i++) {
        const u = i / ARC_SEGMENTS;
        // quadratic Bezier through the bowed control point
        pt.copy(p0).multiplyScalar((1 - u) * (1 - u)).addScaledVector(ctrl, 2 * u * (1 - u)).addScaledVector(p1, u * u);
        pts.push(pt.x, pt.y, pt.z);
      }
      l.line.geometry.setPositions(pts);
    }
  }

  // ------------------------------------------------------------ pointer ---

  private onPointerMove = (e: PointerEvent): void => {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    this.pointerDirty = true;
  };

  private onPointerLeave = (): void => {
    this.pointer = null;
    this.pointerDirty = false;
    this.setHover(null);
  };

  private pick(): void {
    this.pointerDirty = false;
    if (!this.pointer) return;
    const { clientWidth: w, clientHeight: h } = this.renderer.domElement;
    const ndc = new THREE.Vector2((this.pointer.x / w) * 2 - 1, -(this.pointer.y / h) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const meshes = [...this.sheets.values()].filter((s) => s.group.visible).map((s) => s.mesh);
    const hit = ray.intersectObjects(meshes, false)[0];
    if (!hit || hit.instanceId === undefined) return this.setHover(null);
    const s = this.sheets.get(hit.object.userData.sheet as string)!;
    const r = Math.floor(hit.instanceId / s.cols);
    const c = hit.instanceId % s.cols;
    const value = s.values[r][c];
    const rowName = s.spec.rowLabels?.[r] ?? String(r);
    this.setHover({ sheet: s.spec.id, r, c, value, label: `${s.frameLabel} [${rowName}, ${c}] = ${exact(value)}` });
  }

  private setHover(h: HoverInfo | null): void {
    const same = h?.sheet === this.hover?.sheet && h?.r === this.hover?.r && h?.c === this.hover?.c;
    if (h && this.pointer) {
      this.tip.style.display = 'block';
      this.tip.style.left = `${this.pointer.x}px`;
      this.tip.style.top = `${this.pointer.y}px`;
      this.tip.textContent = h.label;
    } else {
      this.tip.style.display = 'none';
    }
    if (same) return;
    const prev = this.hover;
    this.hover = h;
    for (const id of new Set([prev?.sheet, h?.sheet])) {
      const s = id ? this.sheets.get(id) : undefined;
      if (s) this.computeTargets(s);
    }
    this.onHover?.(h);
  }

  private resize(): void {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h);
    this.labels.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    for (const l of this.links) l.mat.resolution.set(w, h);
  }
}
