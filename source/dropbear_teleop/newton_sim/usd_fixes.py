"""CONTRACTS section 0.1 plant fixes for the Newton import (in memory; the USD on P: is never modified).

Mirrors ``dropbear_teleop.robots.spawn.apply_stage_fixes`` (the Isaac implementation, which needs
Isaac Lab to import) using the same pure-Python constants from
:mod:`dropbear_teleop.robots.dropbear_names`, so both simulators load the same plant:

* deactivate the three jointless 18 g knee bearings (``ORPHAN_BODIES``);
* zero ``physxJoint:jointFriction`` wherever it is authored (``USD_JOINT_FRICTION``);
* override the left-knee closure axis ``LL_Revolute121`` X -> Z (``JOINT_AXIS_FIXES``);
* raise zero principal inertia components to ``MIN_PRINCIPAL_INERTIA`` (the bicep links);
* CONTRACTS 0.2 (default, opt-out ``authored_ankle_tierods=True`` / ``$DROPBEAR_AUTHORED_ANKLE=1``): retype the
  ankle crank->tie-rod loop closures ``SPHERICAL_JOINT_FIXES`` revolute -> spherical. SolverMuJoCo then maps each
  to one CONNECT equality (3 translational rows) instead of the revolute's two CONNECTs (5 rows).

* Neck (default, opt-out ``authored_neck=True`` / ``$DROPBEAR_AUTHORED_NECK=1``): make the head a true Stewart platform.
  The real neck has a universal joint at both ends of each leg, and with lead screws holding the leg lengths the head
  has exactly six degrees of freedom. As authored, each leg's twist is also locked (legs 2-6 are welded to the head
  through their top joints) and leg 1 lost one top axis to a CAD merge, so the head is over-constrained: driven with
  the right leg lengths it barely turns (20 deg of yaw asked, 0.3 deg obtained, closures strained 9-13 mm). The fix
  retypes leg 1's top revolute ``NECK_TOP_TREE_JOINT`` to a ball joint, and the five closing welds
  ``NECK_TOP_CLOSURES`` to ball joints placed at the centre of each leg's top universal joint (where its two axes pass
  closest), so every leg acts as universal-prismatic-ball: each one holds a length and nothing else.

Call it on a stage whose edit target is the session layer (Codex's ``prepare_stage`` sets that).
"""
from __future__ import annotations

from ..robots.dropbear_names import (
    JOINT_AXIS_FIXES,
    MIN_PRINCIPAL_INERTIA,
    NECK_TOP_CLOSURES,
    NECK_TOP_TREE_JOINT,
    ORPHAN_BODIES,
    USD_JOINT_FRICTION,
    authored_ankle_requested,
    authored_neck_requested,
    spherical_joint_fixes,
)


def find_orphan_bodies(stage, root_body: str) -> list[dict]:
    """Rigid bodies that no enabled joint references (except the articulation root)."""
    from pxr import UsdPhysics

    referenced = set()
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            if not j.GetJointEnabledAttr().Get():
                continue
            referenced |= {str(t) for t in j.GetBody0Rel().GetTargets()}
            referenced |= {str(t) for t in j.GetBody1Rel().GetTargets()}
    out = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and path not in referenced and path != root_body:
            mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get() if prim.HasAPI(UsdPhysics.MassAPI) else None
            out.append({"path": path, "mass_kg": float(mass or 0.0)})
    return out


def _neck_fix(stage, joints: dict) -> list[dict]:
    """Leg 1's top revolute -> ball; legs 2-6's closing welds -> balls at their top universal-joint centres."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from ..teleop.neck import geometry

    top = geometry()["top"]  # top joint centres, world at rest (same USD, pinned by SHA-256)
    out = []
    tree = joints.get(NECK_TOP_TREE_JOINT)
    if tree is None or tree.GetTypeName() != "PhysicsRevoluteJoint" or UsdPhysics.Joint(tree).GetExcludeFromArticulationAttr().Get():
        raise ValueError(f"{NECK_TOP_TREE_JOINT} is not the authored tree revolute (USD revision changed?)")
    tree.SetTypeName("PhysicsSphericalJoint")
    out.append({"joint": NECK_TOP_TREE_JOINT, "from": "PhysicsRevoluteJoint", "to": "PhysicsSphericalJoint", "tree": True})
    for name, leg in NECK_TOP_CLOSURES.items():
        prim = joints.get(name)
        if prim is None or prim.GetTypeName() != "PhysicsFixedJoint" or not UsdPhysics.Joint(prim).GetExcludeFromArticulationAttr().Get():
            raise ValueError(f"{name} is not the authored closing weld (USD revision changed?)")
        j = UsdPhysics.Joint(prim)
        centre = Gf.Vec3d(*map(float, top[leg - 1]))
        for rel, pos_attr in ((j.GetBody0Rel(), j.GetLocalPos0Attr()), (j.GetBody1Rel(), j.GetLocalPos1Attr())):
            body = stage.GetPrimAtPath(rel.GetTargets()[0])
            to_local = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
            pos_attr.Set(Gf.Vec3f(*to_local.Transform(centre)))
        prim.SetTypeName("PhysicsSphericalJoint")
        out.append({"joint": name, "from": "PhysicsFixedJoint", "to": "PhysicsSphericalJoint", "leg": leg,
                    "centre_w": [round(float(c), 5) for c in top[leg - 1]]})
    return out


def apply_contract_fixes(stage, root_path: str = "/humanoid", root_body: str = "/humanoid/world",
                         authored_ankle_tierods: bool | None = None, authored_neck: bool | None = None) -> dict:
    """Apply the section 0.1 fixes (and the 0.2 ankle retype unless the authored ankle is requested) below
    ``root_path``; return what changed (fails closed on mismatch)."""
    from pxr import Gf, Usd, UsdPhysics

    root = stage.GetPrimAtPath(root_path)
    authored = authored_ankle_requested(authored_ankle_tierods)
    changed: dict = {"orphans_detected": find_orphan_bodies(stage, root_body), "deactivated": [], "friction": [],
                     "axis": [], "inertia": [], "spherical": [], "authored_ankle_tierods": authored,
                     "neck": [], "authored_neck": authored_neck_requested(authored_neck)}
    detected = sorted(o["path"].rsplit("/", 1)[-1] for o in changed["orphans_detected"])
    if detected != sorted(ORPHAN_BODIES):
        raise ValueError(f"jointless bodies {detected} differ from CONTRACTS 0.1 ORPHAN_BODIES {sorted(ORPHAN_BODIES)}"
                         " (USD revision changed?)")
    for name in ORPHAN_BODIES:
        prim = stage.GetPrimAtPath(f"{root_path}/{name}")
        if not prim.IsValid():
            raise ValueError(f"orphan body {root_path}/{name} not found")
        prim.SetActive(False)
        changed["deactivated"].append(name)
    joints = {p.GetName(): p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)}
    for name, prim in joints.items():
        attr = prim.GetAttribute("physxJoint:jointFriction")
        if attr and attr.HasAuthoredValue():
            changed["friction"].append({"joint": name, "from": float(attr.Get()), "to": 0.0,
                                        "expected": USD_JOINT_FRICTION.get(name)})
            attr.Set(0.0)
    for name, axis in JOINT_AXIS_FIXES.items():
        if name not in joints:
            raise ValueError(f"joint {name} not found for axis override")
        attr = UsdPhysics.RevoluteJoint(joints[name]).GetAxisAttr()
        changed["axis"].append({"joint": name, "from": str(attr.Get()), "to": axis})
        attr.Set(axis)
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.MassAPI) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            attr = UsdPhysics.MassAPI(prim).GetDiagonalInertiaAttr()
            value = attr.Get()
            if value is not None and min(value) <= 0.0:
                fixed = Gf.Vec3f(*(max(float(v), MIN_PRINCIPAL_INERTIA) for v in value))
                changed["inertia"].append({"body": prim.GetName(), "from": list(value), "to": list(fixed)})
                attr.Set(fixed)
    for name in spherical_joint_fixes(authored):
        if name not in joints:
            raise ValueError(f"joint {name} not found for the CONTRACTS 0.2 spherical retype")
        prim = joints[name]
        if not UsdPhysics.Joint(prim).GetExcludeFromArticulationAttr().Get():
            raise ValueError(f"{name} is not a loop closure: refusing to retype a tree joint")
        type_from = prim.GetTypeName()
        if type_from not in ("PhysicsRevoluteJoint", "PhysicsSphericalJoint"):
            raise ValueError(f"{name} is a {type_from}, expected PhysicsRevoluteJoint")
        prim.SetTypeName("PhysicsSphericalJoint")
        changed["spherical"].append({"joint": name, "from": type_from, "to": "PhysicsSphericalJoint"})
    if not changed["authored_neck"]:
        changed["neck"] = _neck_fix(stage, joints)
    return changed
