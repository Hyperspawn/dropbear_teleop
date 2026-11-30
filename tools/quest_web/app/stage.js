// Renderer, scene, light. A dark studio: the gloss-black shells look like something only when they have strip lights
// to reflect, so the environment map is a few soft light strips in a black room, built here (no image to download).
import * as THREE from "three";
import { ink } from "./look.js";

function studioEnvironment(renderer) {
  const room = new THREE.Scene();
  room.add(new THREE.Mesh(new THREE.BoxGeometry(20, 10, 20), new THREE.MeshBasicMaterial({ color: 0x050505, side: THREE.BackSide })));
  const strip = (w, h, intensity, position, rotation) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(0xfff6e8).multiplyScalar(intensity), side: THREE.DoubleSide }));
    m.position.set(...position);
    m.rotation.set(...rotation);
    room.add(m);
  };
  strip(7, 0.6, 7.0, [0, 4.6, 0], [Math.PI / 2, 0, 0]);          // long overhead strip
  strip(0.5, 4.5, 5.0, [-6.5, 2.2, 1.5], [0, Math.PI / 2, 0]);    // key side, tall
  strip(0.3, 4.0, 5.0, [5.5, 2.0, -5.0], [0, -Math.PI / 4, 0]);   // rim, behind right
  strip(0.3, 4.0, 4.0, [-5.5, 2.0, -5.0], [0, Math.PI / 4, 0]);   // rim, behind left
  strip(3.0, 0.25, 2.0, [0, 0.3, 6.0], [0, Math.PI, 0]);          // low front kicker
  // two large dim fields, so a gloss-black panel facing you shows a soft gradient instead of a hole
  strip(9, 6, 0.35, [0, 3.0, 9.8], [0, Math.PI, 0]);              // behind the viewer
  strip(9, 9, 0.22, [0, 4.9, 0], [Math.PI / 2, 0, 0]);            // ceiling
  const pmrem = new THREE.PMREMGenerator(renderer);
  const env = pmrem.fromScene(room, 0.03).texture;
  pmrem.dispose();
  return env;
}

function radialTexture(stops) {
  const c = Object.assign(document.createElement("canvas"), { width: 256, height: 256 });
  const g = c.getContext("2d").createRadialGradient(128, 128, 0, 128, 128, 128);
  for (const [at, color] of stops) g.addColorStop(at, color);
  const x = c.getContext("2d");
  x.fillStyle = g;
  x.fillRect(0, 0, 256, 256);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export function createStage(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.35;
  renderer.setClearColor(0x000000, 0);  // the flat view's backdrop is the page's own gradient (index.html)
  renderer.xr.enabled = true;
  renderer.xr.setReferenceSpaceType("local-floor");
  renderer.xr.setFoveation(1);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const background = new THREE.Color(ink.bg);
  scene.fog = new THREE.Fog(background, 7, 16);
  scene.environment = studioEnvironment(renderer);

  // black parts read by their edges: a soft key in front, and two hard rims from behind that draw the silhouette
  const key = new THREE.DirectionalLight(0xfff3e4, 1.8);
  key.position.set(-2.5, 4.0, 3.0);
  const rimRight = new THREE.DirectionalLight(0xeef1f5, 3.0);
  rimRight.position.set(3.0, 3.0, -3.5);
  const rimLeft = new THREE.DirectionalLight(0xfff0dc, 2.2);
  rimLeft.position.set(-3.0, 2.2, -3.0);
  scene.add(key, rimRight, rimLeft, new THREE.HemisphereLight(0x3a3631, 0x0a0908, 0.9));

  // the floor of the flat view: a pool of warm black under the robot that fades into the backdrop, no edge
  const floor = new THREE.Mesh(new THREE.CircleGeometry(6, 96), new THREE.MeshBasicMaterial({
    map: radialTexture([[0, "rgba(30,27,23,0.95)"], [0.25, "rgba(20,18,16,0.8)"], [1, "rgba(11,10,9,0)"]]), transparent: true, depthWrite: false, fog: false }));
  floor.rotation.x = -Math.PI / 2;
  scene.add(floor);

  return {
    renderer, scene, floor,
    /** Passthrough shows the room: no background, no floor, no fog. */
    setPassthrough(on) {
      scene.fog = on ? null : new THREE.Fog(background, 7, 16);
      floor.visible = !on;
    },
  };
}

/** The robot's footprint on the floor: a hairline ring with a tick every 15 degrees, a notch where it faces, and a soft
 *  contact shadow. In passthrough it sits on your real floor, so you can see where the robot stands and which way it looks. */
export function createFootprint() {
  const g = new THREE.Group();
  const line = new THREE.LineBasicMaterial({ color: ink.muted, transparent: true, opacity: 0.55 });
  const pts = [];
  const r = 0.42;
  for (let i = 0; i <= 128; i++) {
    const a = (i / 128) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * r, 0, Math.sin(a) * r));
  }
  g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), line));
  const ticks = [];
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2, l = i % 6 === 0 ? 0.035 : 0.016;
    ticks.push(new THREE.Vector3(Math.cos(a) * r, 0, Math.sin(a) * r), new THREE.Vector3(Math.cos(a) * (r + l), 0, Math.sin(a) * (r + l)));
  }
  g.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(ticks), line));
  // the notch: the robot faces -z in this group (its forward)
  const notch = new THREE.Mesh(new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, -r - 0.06), new THREE.Vector3(-0.022, 0, -r - 0.012), new THREE.Vector3(0.022, 0, -r - 0.012)]),
  new THREE.MeshBasicMaterial({ color: ink.ivory, side: THREE.DoubleSide }));
  g.add(notch);
  const shadow = new THREE.Mesh(new THREE.CircleGeometry(0.38, 48), new THREE.MeshBasicMaterial({
    map: radialTexture([[0, "rgba(0,0,0,0.75)"], [0.6, "rgba(0,0,0,0.3)"], [1, "rgba(0,0,0,0)"]]), transparent: true, depthWrite: false }));
  shadow.rotation.x = -Math.PI / 2;
  g.add(shadow);
  g.position.y = 0.002;
  return g;
}
