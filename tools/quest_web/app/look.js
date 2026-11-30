// The look, shared by everything that draws Dropbear (this page, and later the Hyperspawn web platform).
// Hyperspawn's rules: warm near-black surfaces, mineral grey rules, ivory type. Colour carries meaning, once each:
// ochre = above rated torque, vermilion = at a limit. The robot's own light lines are ivory, never a warning colour.
import * as THREE from "three";

export const ink = {
  bg: "#0b0a09",
  surface: "#141210",
  raised: "#1c1a17",
  rule: "#34312d",
  ivory: "#ece6da",
  muted: "#8f897f",
  faint: "#5b5751",
  ochre: "#d2a043",
  vermilion: "#ff4a26",
};

export const font = "Satoshi, system-ui, -apple-system, 'Segoe UI', sans-serif";

/** One material per kind of part, by the material names in dropbear.glb and carapace.glb (tools/build_look.py). */
export function makeMaterials() {
  const std = (color, roughness, metalness, extra = {}) =>
    new THREE.MeshStandardMaterial({ color, roughness, metalness, envMapIntensity: 1.0, ...extra });
  const flat = { flatShading: true };
  const mats = {
    // the bare robot: machined and printed facets, drawn flat (the hardware meshes carry no normals)
    print: std(0x141416, 0.62, 0.0, flat),
    alu: std(0x2a2b2f, 0.4, 1.0, flat),        // black-anodised extrusion
    motor: std(0x1b1c20, 0.34, 0.85, flat),
    steel: std(0x9a9da2, 0.3, 1.0, flat),
    hand_dark: std(0x101114, 0.42, 0.0),
    hand_light: std(0x8c8883, 0.3, 1.0),         // titanium
    hand_accent: std(0xe9e3d6, 0.4, 0.0),
    // the carapace (Mk.13 APEX): piano-black shells, satin titanium keel and cuffs, one ivory light line
    shell_A: std(0x08080a, 0.2, 0.0, { envMapIntensity: 1.5 }),
    shell_B: std(0x8c8883, 0.3, 1.0),
    light: new THREE.MeshBasicMaterial({ color: 0xf3ede2, toneMapped: false }),
  };
  for (const [name, m] of Object.entries(mats)) m.name = name;   // DropbearModel.freeze merges by material name
  return mats;
}

/** A canvas 2D context with the type defaults this look uses. */
export function pen(canvas) {
  const c = canvas.getContext("2d");
  c.textBaseline = "middle";
  return c;
}
