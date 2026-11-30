// Dropbear as a three.js object: the robot (dropbear.glb), its carapace (carapace.glb), and a gauge ring at every arm
// motor showing that motor's torque against its datasheet. Poses are body poses in the robot's world frame (z up), the
// frame the simulator and the real robot report.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { ink, makeMaterials } from "./look.js";

const GAUGE_VERTEX = `varying vec2 vP; void main() { vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
// fill: |torque| / peak; rated: rated / peak; hold: the most so far / peak. 0 at the top, clockwise.
const GAUGE_FRAGMENT = `
uniform float fill, rated, hold; uniform vec3 color, base; varying vec2 vP;
void main() {
  float a = fract(atan(vP.x, vP.y) / 6.2831853 + 1.0);
  float on = step(a, fill);
  float mark = max(1.0 - step(0.007, abs(a - rated)), 1.0 - step(0.005, abs(a - hold)) * step(0.004, hold));
  vec3 c = mix(base, color, on);
  c = mix(c, vec3(0.93, 0.9, 0.85), mark * (1.0 - on));
  gl_FragColor = vec4(c, max(mix(0.28, 0.95, on), mark * 0.9));
}`;

export class DropbearModel extends THREE.Group {
  constructor() {
    super();
    this.align = new THREE.Group();          // y up, the robot looking down -z
    this.align.rotation.y = Math.PI / 2;
    this.world = new THREE.Group();          // the robot's own frame: x forward, y left, z up
    this.world.rotation.x = -Math.PI / 2;
    this.align.add(this.world);
    this.add(this.align);
    this.nodes = {};
    this.shells = [];
    this.gauges = [];
    this.materials = makeMaterials();
  }

  async load(base = "/") {
    const loader = new GLTFLoader();
    const [robot, carapace] = await Promise.all([loader.loadAsync(base + "dropbear.glb"), loader.loadAsync(base + "carapace.glb")]);
    const dress = (o) => o.traverse((m) => { if (m.isMesh) m.material = this.materials[m.material?.name] ?? this.materials.print; });
    for (const n of [...robot.scene.children]) {
      dress(n);
      this.world.add(n);
      this.nodes[n.name] = n;
    }
    for (const n of [...carapace.scene.children]) {
      const host = this.nodes[n.userData.body];
      if (!host) continue;
      dress(n);
      n.traverse((o) => { o.userData.shell = true; });
      host.add(n);
      this.shells.push(n);
    }
    return this;
  }

  /** Centre the robot on its footprint (the CAD's root is 7 cm off the body's midline). */
  centre(midlineY) {
    this.world.position.z = midlineY;
  }

  setPose(name, p, q) {
    const n = this.nodes[name];
    if (!n) return;
    n.position.copy(p);
    n.quaternion.copy(q);
  }

  showCarapace(on) {
    for (const s of this.shells) s.visible = on;
  }

  /** Merge every body that never moves, one mesh per material, so the headset draws the robot in a few dozen calls
   *  instead of a few hundred. Call it once the bodies are posed; the bodies in `moving` stay separate. */
  freeze(moving) {
    this.world.updateMatrixWorld(true);
    const toWorld = new THREE.Matrix4().copy(this.world.matrixWorld).invert();
    const byMaterial = new Map();
    for (const [name, node] of Object.entries(this.nodes)) {
      if (moving.has(name)) continue;
      node.traverse((m) => {
        if (!m.isMesh || !m.visible) return;
        const g = new THREE.BufferGeometry();
        const mat = new THREE.Matrix4().multiplyMatrices(toWorld, m.matrixWorld);
        for (const key of ["position", "normal"]) {
          const a = m.geometry.getAttribute(key);
          if (!a) continue;
          const out = new Float32Array(a.count * 3);
          for (let i = 0; i < a.count; i++) { out[3 * i] = a.getX(i); out[3 * i + 1] = a.getY(i); out[3 * i + 2] = a.getZ(i); }
          g.setAttribute(key, new THREE.BufferAttribute(out, 3));
        }
        g.setIndex(new THREE.BufferAttribute(Uint32Array.from(m.geometry.index.array), 1));
        g.applyMatrix4(mat);
        const owner = m.userData.shell ? "shell" : "robot";  // shells hide with the carapace switch
        const k = owner + ":" + m.material.name + ":" + (g.getAttribute("normal") ? "n" : "flat");  // merge only like with like
        if (!byMaterial.has(k)) byMaterial.set(k, { material: m.material, owner, parts: [] });
        byMaterial.get(k).parts.push(g);
      });
      node.removeFromParent();
      delete this.nodes[name];
    }
    const kept = [];
    for (const [key, { material, owner, parts }] of byMaterial) {
      const geometry = mergeGeometries(parts);
      if (!geometry) { console.warn(`dropbear: could not merge ${key}`); continue; }
      const merged = new THREE.Mesh(geometry, material);
      this.world.add(merged);
      if (owner === "shell") kept.push(merged);
    }
    this.shells = this.shells.filter((s) => moving.has(s.parent?.name)).concat(kept);
  }

  /** A gauge ring at each motor's joint, on the body the motor turns. `motors`: /motors.json entries with a gauge. */
  addGauges(motors) {
    const ringFor = (radius) => new THREE.RingGeometry(radius - 0.0015, radius + 0.0015, 128, 1);
    for (const m of motors) {
      const host = m.gauge && this.nodes[m.gauge.body];
      if (!host) { this.gauges.push(null); continue; }
      const material = new THREE.ShaderMaterial({
        vertexShader: GAUGE_VERTEX, fragmentShader: GAUGE_FRAGMENT, transparent: true, depthTest: false, depthWrite: false,
        uniforms: { fill: { value: 0 }, rated: { value: m.rated / m.peak }, hold: { value: 0 },
          color: { value: new THREE.Color(ink.ivory) }, base: { value: new THREE.Color(ink.faint) } } });
      const ring = new THREE.Mesh(ringFor(m.peak >= 40 ? 0.05 : 0.042), material);
      ring.position.fromArray(m.gauge.anchor);
      ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3().fromArray(m.gauge.axis).normalize());
      ring.renderOrder = 10;
      host.add(ring);
      this.gauges.push(ring);
    }
  }

  /** state: 0 within rated, 1 above rated, 2 at a limit. */
  setGauge(i, fill, hold, state) {
    const g = this.gauges[i];
    if (!g) return;
    g.material.uniforms.fill.value = Math.min(fill, 1);
    g.material.uniforms.hold.value = Math.min(hold, 1);
    g.material.uniforms.color.value.set(state === 2 ? ink.vermilion : state === 1 ? ink.ochre : ink.ivory);
  }

  showGauges(on) {
    for (const g of this.gauges) if (g) g.visible = on;
  }
}

/** The tracked point at each hand: a thin ring and a dot that always face you. */
export function createReticle() {
  const g = new THREE.Group();
  const material = new THREE.MeshBasicMaterial({ color: ink.muted, transparent: true, depthTest: false, toneMapped: false });
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.016, 0.0185, 48), material);
  const dot = new THREE.Mesh(new THREE.CircleGeometry(0.0035, 16), material);
  ring.renderOrder = dot.renderOrder = 11;
  g.add(ring, dot);
  g.userData.material = material;
  return g;
}
