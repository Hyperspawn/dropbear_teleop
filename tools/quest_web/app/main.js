// The teleop page: the robot in your room, its arms on your grips, its motors on its joints.
// Packet layouts are in source/dropbear_teleop/teleop/quest.py (RX: what this page sends, TX: what it receives).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { ink } from "./look.js";
import { createFootprint, createStage } from "./stage.js";
import { DropbearModel, createReticle } from "./robot.js";
import { HeadLine, MotorPanel, Motors, WristReadout } from "./hud.js";

// ?emulate: a simulated Quest 3 in a desktop browser (tests only); window.xrDevice drives it
if (new URLSearchParams(location.search).has("emulate")) {
  const { XRDevice, metaQuest3 } = await import("https://esm.sh/iwer@2");
  const dev = new XRDevice(metaQuest3);
  dev.installRuntime({ forceInstall: true });
  window.xrDevice = dev;
}

const N_BUTTONS = 5, RX_ROBOT = 48 + 2 * N_BUTTONS, RX_LEN = RX_ROBOT + 3 + 1;
const PHASE_TEXT = ["Waiting for the simulator", "Moving to the standing pose", "Settling", "Ready", "Arms going back to rest"];
const el = (id) => document.getElementById(id);
await document.fonts.load(`500 30px Satoshi`).catch(() => null);

// ------------------------------------------------------------------- the room and the robot
const stage = createStage(el("view"));
const { renderer, scene } = stage;
const flatCamera = new THREE.PerspectiveCamera(34, innerWidth / innerHeight, 0.05, 60);
flatCamera.position.set(-2.1, 1.55, 1.45);
const orbit = new OrbitControls(flatCamera, renderer.domElement);
orbit.target.set(0, 1.12, -1.0);
orbit.enableDamping = true;

const base = new THREE.Group();          // where the robot stands in the room; it looks down -z
base.position.set(0, 0, -1.0);
scene.add(base);
base.add(createFootprint());

const [stand, motorInfo] = await Promise.all([fetch("/stand.json").then((r) => r.json()), fetch("/motors.json").then((r) => r.json())]);
const TX_MOTORS = motorInfo.tx_motors, TX_NECK = motorInfo.tx_neck, TX_BODIES = motorInfo.tx_bodies, MOTORS = motorInfo.motors;
const armNames = stand.arm;
const model = await new DropbearModel().load("/");
base.add(model);
const at = (i) => [new THREE.Vector3().fromArray(stand.p[i]), new THREE.Quaternion(stand.q[i][1], stand.q[i][2], stand.q[i][3], stand.q[i][0])];
stand.names.forEach((name, i) => model.setPose(name, ...at(i)));
const armY = (prefix) => { const ys = stand.names.flatMap((n, i) => (n.startsWith(prefix) ? [stand.p[i][1]] : [])); return ys.reduce((s, y) => s + y, 0) / ys.length; };
model.centre(0.5 * (armY("LH_") + armY("RH_")));
model.freeze(new Set(armNames));
model.addGauges(MOTORS);
const [rootP, rootQ] = at(stand.names.indexOf("world"));
el("state").dataset.loaded = "1";

const marker = { left: createReticle(), right: createReticle() };
model.world.add(marker.left, marker.right);

const head = new HeadLine();
head.mesh.position.set(0, 2.02, 0);
base.add(head.mesh);

// ------------------------------------------------------------------- what the page shows
const motors = new Motors(MOTORS);
const hudCanvas = el("hud");
const panel = new MotorPanel(hudCanvas, motors, motorInfo.supply_v);
const panelMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.66, 0.66 * hudCanvas.height / hudCanvas.width),
  new THREE.MeshBasicMaterial({ map: panel.texture, transparent: true, toneMapped: false }));
panelMesh.visible = false;
scene.add(panelMesh);
const wrist = new WristReadout();
let showPanel = true, showCarapace = true, hudDirty = true, hudNext = 0, inFront = false;

function setCarapace(on) {
  showCarapace = on;
  model.showCarapace(on);
  el("carapace").setAttribute("aria-pressed", String(on));
}
function setPanel(on) {
  showPanel = on;
  panelMesh.visible = on && renderer.xr.isPresenting;
  hudCanvas.hidden = !on;
  el("motors").setAttribute("aria-pressed", String(on));
}
el("carapace").addEventListener("click", () => setCarapace(!showCarapace));
el("motors").addEventListener("click", () => setPanel(!showPanel));

// ------------------------------------------------------------------- state from the simulator (or, later, the robot)
let ws = null, lastServerT = 0, state = null;
const relP = new THREE.Vector3(), relQ = new THREE.Quaternion();
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) => {
    state = new Float64Array(e.data);
    lastServerT = state[0];
    armNames.forEach((name, i) => {
      const o = TX_BODIES + 7 * i;
      if (state[o + 3] === 0 && state[o + 4] === 0 && state[o + 5] === 0 && state[o + 6] === 0) return;
      relP.set(state[o], state[o + 1], state[o + 2]).applyQuaternion(rootQ).add(rootP);
      relQ.set(state[o + 4], state[o + 5], state[o + 6], state[o + 3]);
      model.setPose(name, relP, new THREE.Quaternion().multiplyQuaternions(rootQ, relQ));
    });
    for (const [k, side] of ["left", "right"].entries()) {
      relP.set(state[6 + 3 * k], state[7 + 3 * k], state[8 + 3 * k]).applyQuaternion(rootQ).add(rootP);
      marker[side].position.copy(relP);
    }
    motors.read(state, TX_MOTORS, state[0]);
    panel.linkMs = state[13];
    panel.headFollow = state[14] > 0.5;
    panel.neckStrokeMm = 1000 * motorInfo.neck_stroke_m;
    for (let i = 0; i < 6; i++) panel.neckMm[i] = -1000 * state[TX_NECK + i];  // the screws extend as q goes negative
    MOTORS.forEach((m, i) => {
      const v = motors.now[i];
      model.setGauge(i, Math.abs(v.tau) / m.peak, v.max / m.peak, motors.status(i)[0]);
    });
    hudDirty = true;
    showState();
  };
  ws.onclose = () => { state = null; showState(); setTimeout(connect, 1000); };
}
connect();

let following = "", stateText = "";
function showState() {
  if (!state) { stateText = "No connection to the PC"; el("state").textContent = "Connecting"; head.set(stateText); return; }
  const tone = (engaged, err) => (!engaged ? ink.muted : err > 20 ? ink.vermilion : ink.ivory);
  marker.left.userData.material.color.set(tone(state[2], state[4]));
  marker.right.userData.material.color.set(tone(state[3], state[5]));
  const held = [state[2] ? "Left" : "", state[3] ? "right" : ""].filter(Boolean).join(" and ");
  following = held ? `${held.replace(/^right/, "Right")} arm following${state[12] ? ", mirrored" : ""}` : "";
  const reach = (state[2] && state[4] > 20) || (state[3] && state[5] > 20);
  const idle = inFront && motorInfo.mirror ? "Hold a grip. It will mirror you" : "Hold a grip to move an arm";
  stateText = state[1] !== 3 ? PHASE_TEXT[state[1]] ?? "" : reach ? "Out of reach. Let go and grip again" : following || idle;
  el("state").textContent = `Simulation · ${stateText}`;
  head.set(stateText);
}

// ------------------------------------------------------------------- entering the headset
const button = el("enter");
const ar = navigator.xr && (await navigator.xr.isSessionSupported("immersive-ar").catch(() => false));
const vr = !ar && navigator.xr && (await navigator.xr.isSessionSupported("immersive-vr").catch(() => false));
if (ar || vr) {
  button.disabled = false;
  button.textContent = ar ? "Enter passthrough" : "Enter VR";
} else {
  button.textContent = window.isSecureContext ? "Open this page in the headset" : "Needs https or localhost";
}
button.addEventListener("click", async () => {
  const session = await navigator.xr.requestSession(ar ? "immersive-ar" : "immersive-vr", { requiredFeatures: ["local-floor"] });
  await renderer.xr.setSession(session);
});
let placed = false;
renderer.xr.addEventListener("sessionstart", () => { stage.setPassthrough(!!ar); placed = false; panelMesh.visible = showPanel; });
renderer.xr.addEventListener("sessionend", () => { stage.setPassthrough(false); panelMesh.visible = false; });
for (const i of [0, 1]) {
  const grip = renderer.xr.getControllerGrip(i);
  grip.addEventListener("connected", (e) => { if (e.data.handedness === "left") grip.add(wrist.mesh); });
  grip.addEventListener("disconnected", () => { if (wrist.mesh.parent === grip) grip.remove(wrist.mesh); });
  scene.add(grip);
}

// ------------------------------------------------------------------- the frame loop: read the headset, send, draw
const packet = new Float64Array(RX_LEN);
const headM = new THREE.Matrix4(), headPos = new THREE.Vector3(), forward = new THREE.Vector3(), right = new THREE.Vector3();
const UP = new THREE.Vector3(0, 1, 0), toRobot = new THREE.Vector3(), side = new THREE.Vector3();
const pressedBefore = { a: false, x: false };
let tPrev = 0;

function placeInFront() {
  // one metre ahead, with its back to you: your left hand is its left arm
  base.position.set(headPos.x + forward.x, 0, headPos.z + forward.z);
  base.rotation.y = Math.atan2(-forward.x, -forward.z);
  placed = true;
}

function readHeadset(frame, dt) {
  packet.fill(NaN);
  const ref = renderer.xr.getReferenceSpace();
  const viewer = frame.getViewerPose(ref);
  if (viewer) {
    packet.set(viewer.transform.matrix, 0);
    headM.fromArray(viewer.transform.matrix);
    headPos.setFromMatrixPosition(headM);
    forward.set(0, 0, -1).transformDirection(headM).setY(0).normalize();
    right.crossVectors(forward, UP);
    if (!placed) placeInFront();
    // the robot's front is (-sin yaw, -cos yaw) in this frame; the same test the PC makes when a grip closes
    inFront = -Math.sin(base.rotation.y) * (headPos.x - base.position.x) - Math.cos(base.rotation.y) * (headPos.z - base.position.z) > 0;
    // the head line and the motors panel face you; the panel stands beside the robot, on your right
    toRobot.subVectors(base.position, headPos).setY(0).normalize();
    side.crossVectors(toRobot, UP);
    panelMesh.position.copy(base.position).addScaledVector(side, 0.85).setY(1.2);
    panelMesh.lookAt(headPos);
  }
  // the room is fixed while a hand is moving an arm: the mapping was set when the grip closed
  let anyGrip = false;
  for (const src of frame.session.inputSources) if ((src.gamepad?.buttons[1]?.value ?? 0) >= 0.4) anyGrip = true;
  for (const src of frame.session.inputSources) {
    const k = src.handedness === "left" ? 0 : src.handedness === "right" ? 1 : -1;
    if (k < 0 || !src.gripSpace || !src.gamepad) continue;
    const pose = frame.getPose(src.gripSpace, ref);
    if (pose) packet.set(pose.transform.matrix, 16 + 16 * k);
    const b = src.gamepad.buttons, a = src.gamepad.axes, o = 48 + N_BUTTONS * k;
    packet[o] = b[1]?.value ?? 0;
    packet[o + 1] = b[0]?.value ?? 0;
    packet[o + 2] = b[4]?.pressed ? 1 : 0;
    packet[o + 3] = b[5]?.pressed ? 1 : 0;
    packet[o + 4] = b[3]?.pressed ? 1 : 0;
    // A (right): the motors panel. X (left): the carapace.
    const which = k === 1 ? "a" : "x", down = !!b[4]?.pressed;
    if (down && !pressedBefore[which]) (which === "a" ? setPanel(!showPanel) : setCarapace(!showCarapace));
    pressedBefore[which] = down;
    // sticks place the robot in the room (never while a hand is moving an arm)
    const sx = Math.abs(a[2] ?? 0) > 0.25 ? a[2] : 0, sy = Math.abs(a[3] ?? 0) > 0.25 ? a[3] : 0;
    if (!anyGrip) {
      if (k === 0) base.position.addScaledVector(right, sx * dt * 0.8).addScaledVector(forward, -sy * dt * 0.8);
      else base.rotation.y -= sx * dt * 1.2;
    }
  }
  packet[RX_ROBOT] = base.rotation.y;
  packet[RX_ROBOT + 1] = base.position.x;
  packet[RX_ROBOT + 2] = base.position.z;
  packet[RX_LEN - 1] = lastServerT;
  if (ws?.readyState === 1 && ws.bufferedAmount < 4096) ws.send(packet);
}

function drawReadouts() {
  panel.draw();
  const [ws_, words] = motors.worst();
  const link = panel.linkMs > 0 ? `Link ${panel.linkMs.toFixed(0)} ms` : "No link";
  wrist.draw(following || (state && state[1] === 3 ? "Ready" : "Waiting"),
    `${link}${state && state[12] ? " · Mirror" : ""} · Head ${panel.headFollow ? "follows" : "held"}`,
    ws_ ? words : "Motors within limits", ws_ === 2 ? ink.vermilion : ws_ === 1 ? ink.ochre : ink.muted);
}

const camPos = new THREE.Vector3();
renderer.setAnimationLoop((t, frame) => {
  const dt = Math.min((t - tPrev) / 1000, 0.1);
  tPrev = t;
  if (frame) readHeadset(frame, dt);
  else orbit.update();
  const cam = renderer.xr.isPresenting ? renderer.xr.getCamera() : flatCamera;
  cam.getWorldPosition(camPos);
  marker.left.lookAt(camPos);
  marker.right.lookAt(camPos);
  head.mesh.lookAt(camPos);
  if (hudDirty && t >= hudNext) {  // 8 times a second is plenty to read, and cheap on the headset
    drawReadouts();
    hudDirty = false;
    hudNext = t + 125;
  }
  renderer.render(scene, flatCamera);
});

function fitWindow() {
  flatCamera.aspect = innerWidth / innerHeight;
  flatCamera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
}
addEventListener("resize", fitWindow);
fitWindow();
setCarapace(true);
setPanel(true);
drawReadouts();
if (window.xrDevice) window.quest = { THREE, base, marker, nodes: model.nodes, motorNow: motors.now, model, camera: flatCamera, orbit, stage };  // tests only
