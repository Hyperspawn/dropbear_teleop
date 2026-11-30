// What the page tells you, drawn on canvases so the same pixels work on the PC page and in the headset: the motors panel,
// a readout on your left wrist, and the line above the robot's head.
import * as THREE from "three";
import { font, ink, pen } from "./look.js";

const RMS_WINDOW_S = 5;

/** Live motor state, kept per motor: angle, speed, torque, the most so far, and an RMS over about five seconds. */
export class Motors {
  constructor(list) {
    this.list = list;
    this.now = list.map(() => ({ q: 0, dq: 0, tau: 0, max: 0, rms2: 0 }));
    this.t = 0;
  }

  read(state, offset, serverT) {
    const dt = this.t > 0 ? Math.min(Math.max(serverT - this.t, 0), 0.2) : 0;
    this.t = serverT;
    this.list.forEach((m, i) => {
      const v = this.now[i], o = offset + 3 * i;
      v.q = state[o]; v.dq = state[o + 1]; v.tau = state[o + 2];
      v.max = Math.max(v.max, Math.abs(v.tau));
      v.rms2 += (v.tau * v.tau - v.rms2) * Math.min(dt / RMS_WINDOW_S, 1);
    });
  }

  /** What the motor can give right now: the torque-speed line when it drives, the current limit when it brakes. */
  available(i) {
    const m = this.list[i], v = this.now[i];
    if (v.tau * v.dq <= 0) return m.peak;
    return Math.max(0, Math.min(m.saturation * (1 - Math.abs(v.dq) / m.no_load), m.peak));
  }

  /** [0 fine | 1 above rated | 2 at a limit, words] */
  status(i) {
    const m = this.list[i], v = this.now[i], deg = (v.q * 180) / Math.PI, [lo, hi] = m.limits_deg;
    if (Math.abs(v.tau) >= 0.98 * this.available(i)) return [2, "at its torque limit"];
    if (Math.abs(v.dq) >= 0.95 * m.no_load) return [2, "at its speed limit"];
    if (Math.sqrt(v.rms2) > m.rated) return [1, "above rated torque"];
    if (Math.abs(v.dq) >= 0.8 * m.no_load) return [1, "near its speed limit"];
    if (deg < lo + 1.5 || deg > hi - 1.5) return [1, "at its stop"];
    return [0, ""];
  }

  worst() {
    let w = [0, "Within the datasheet limits"];
    this.list.forEach((m, i) => {
      const s = this.status(i);
      if (s[0] > w[0]) w = [s[0], `${m.label} ${s[1]}`];
    });
    return w;
  }
}

const colorOf = (s) => (s === 2 ? ink.vermilion : s === 1 ? ink.ochre : ink.ivory);

/** The motors panel: left arm and right arm side by side, one row per motor, torque against the datasheet. */
export class MotorPanel {
  constructor(canvas, motors, supplyV) {
    this.canvas = canvas;
    this.motors = motors;
    this.supplyV = supplyV;
    this.linkMs = 0;
    this.neckMm = [0, 0, 0, 0, 0, 0];
    this.neckStrokeMm = 50;
    this.headFollow = true;
    this.texture = new THREE.CanvasTexture(canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
  }

  draw() {
    const c = pen(this.canvas), W = this.canvas.width, H = this.canvas.height, M = this.motors;
    c.clearRect(0, 0, W, H);
    c.fillStyle = "rgba(11,10,9,0.94)";
    c.beginPath();
    c.roundRect(0, 0, W, H, 14);
    c.fill();
    const text = (s, x, y, color, size, weight = 400, align = "left") => {
      c.fillStyle = color; c.font = `${weight} ${size}px ${font}`; c.textAlign = align; c.fillText(s, x, y);
    };
    const [ws, words] = M.worst();
    text("Motors", 36, 50, ink.ivory, 34, 500);
    text(words, 36, 92, ws ? colorOf(ws) : ink.muted, 24, 400);
    if (this.linkMs > 0) text(`Link ${this.linkMs.toFixed(0)} ms`, W - 36, 50, this.linkMs > 250 ? ink.vermilion : this.linkMs > 100 ? ink.ochre : ink.muted, 24, 400, "right");
    text(`${this.supplyV.toFixed(0)} V`, W - 36, 92, ink.muted, 24, 400, "right");
    c.fillStyle = ink.rule;
    c.fillRect(36, 124, W - 72, 1);
    const colW = (W - 72 - 40) / 2;
    ["Left arm", "Right arm"].forEach((title, side) => {
      const x0 = 36 + side * (colW + 40);
      text(title, x0, 160, ink.muted, 22, 500);
      for (let r = 0; r < 5; r++) {
        const i = side * 5 + r, m = M.list[i], v = M.now[i];
        const y = 206 + r * 84;
        const [s] = M.status(i);
        const tau = Math.abs(v.tau), frac = (x) => Math.min(x / m.peak, 1);
        text(m.label.replace(/^[LR] /, "").replace(/^./, (ch) => ch.toUpperCase()), x0, y, ink.ivory, 26, 500);
        text(`ID ${m.can_id} · ${Math.round(v.q * 180 / Math.PI) || 0}° · ${Math.abs(v.dq).toFixed(1)} rad/s`, x0, y + 30, ink.muted, 20);
        text(tau.toFixed(1), x0 + colW, y, colorOf(s), 30, 500, "right");
        text(`of ${m.peak.toFixed(0)} N·m`, x0 + colW, y + 30, ink.muted, 20, 400, "right");
        // the bar: hairline to peak, fill to now, ticks at rated and at the most so far
        const by = y + 52;
        c.fillStyle = ink.rule; c.fillRect(x0, by, colW, 2);
        c.fillStyle = colorOf(s); c.fillRect(x0, by - 1, colW * frac(tau), 4);
        c.fillStyle = ink.muted; c.fillRect(x0 + colW * frac(m.rated) - 1, by - 6, 2, 14);
        if (v.max > 0) { c.fillStyle = ink.ivory; c.fillRect(x0 + colW * frac(v.max) - 1, by - 4, 2, 10); }
      }
    });
    // the neck: six lead screws, each bar its stroke, from fully down to fully up
    c.fillStyle = ink.rule;
    c.fillRect(36, 622, W - 72, 1);
    text("Neck", 36, 658, ink.muted, 22, 500);
    text(this.headFollow ? "Following your head" : "Held", W - 36, 658, ink.muted, 22, 400, "right");
    const cell = (W - 72 - 5 * 24) / 6, stroke = this.neckStrokeMm;
    this.neckMm.forEach((mm, i) => {
      const x0 = 36 + i * (cell + 24), near = mm < 2 || mm > stroke - 2;
      text(`${mm.toFixed(1)}`, x0, 700, near ? ink.ochre : ink.ivory, 26, 500);
      text(`Screw ${i + 1}`, x0 + cell, 700, ink.muted, 20, 400, "right");
      c.fillStyle = ink.rule; c.fillRect(x0, 730, cell, 2);
      c.fillStyle = near ? ink.ochre : ink.ivory; c.fillRect(x0, 729, cell * Math.min(Math.max(mm / stroke, 0), 1), 4);
    });
    text(`Bar ends at peak torque. Grey tick: rated. Ivory tick: the most so far. Neck: mm of ${stroke.toFixed(0)}.`, 36, H - 30, ink.faint, 20);
    this.texture.needsUpdate = true;
  }
}

/** A small readout on the left controller, like a watch: what is following, the link, and the motors' state. */
export class WristReadout {
  constructor() {
    this.canvas = Object.assign(document.createElement("canvas"), { width: 512, height: 200 });
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(0.084, 0.0328), new THREE.MeshBasicMaterial({ map: this.texture, transparent: true, toneMapped: false }));
    // above the back of the wrist, tilted to the eyes
    this.mesh.position.set(0, 0.035, 0.045);
    this.mesh.rotation.set(-1.0, 0, 0);
  }

  draw(line1, line2, line3, color3) {
    const c = pen(this.canvas), W = 512, H = 200;
    c.clearRect(0, 0, W, H);
    c.fillStyle = "rgba(11,10,9,0.92)";
    c.beginPath(); c.roundRect(0, 0, W, H, 22); c.fill();
    c.textAlign = "left";
    c.fillStyle = ink.ivory; c.font = `500 44px ${font}`; c.fillText(line1, 26, 52);
    c.fillStyle = ink.muted; c.font = `400 32px ${font}`; c.fillText(line2, 26, 108);
    c.fillStyle = color3; c.font = `400 32px ${font}`; c.fillText(line3, 26, 156);
    this.texture.needsUpdate = true;
  }
}

/** The line above the robot's head. */
export class HeadLine {
  constructor() {
    this.canvas = Object.assign(document.createElement("canvas"), { width: 1024, height: 112 });
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(0.8, 0.0875), new THREE.MeshBasicMaterial({ map: this.texture, transparent: true, toneMapped: false, depthWrite: false }));
    this.text = null;
  }

  set(text) {
    if (text === this.text) return;
    this.text = text;
    const c = pen(this.canvas);
    c.clearRect(0, 0, 1024, 112);
    c.font = `500 46px ${font}`;
    const w = Math.min(c.measureText(text).width + 64, 1024);
    c.fillStyle = "rgba(11,10,9,0.8)";
    c.beginPath(); c.roundRect((1024 - w) / 2, 8, w, 96, 48); c.fill();
    c.fillStyle = ink.ivory; c.textAlign = "center"; c.fillText(text, 512, 58);
    this.texture.needsUpdate = true;
  }
}
