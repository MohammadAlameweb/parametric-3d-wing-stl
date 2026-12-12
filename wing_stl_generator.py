#!/usr/bin/env python3
"""
Parametric 3D Aerospace Wing & Von Karman Nosecone CAD/STL Generator
--------------------------------------------------------------------
1. Lofts a full-span symmetric 3D UAV wing (NACA 2412 root -> NACA 0010 tip)
   with taper, 18-deg leading-edge sweep, 4-deg dihedral, and -3-deg washout
   twist, exporting a watertight Binary STL (uav_tapered_wing.stl).
2. Generates a minimum-wave-drag Von Karman (LD-Haack) supersonic rocket
   nosecone Binary STL (von_karman_nosecone.stl).
3. Compiles a self-contained, zero-CDN interactive 3D CAD viewer
   (wing_3d_viewer.html) with mouse-drag orbit, zoom, wireframe toggle, and
   live aerospace geometric specs.

Usage:
    python wing_stl_generator.py
"""

import json
import math
import struct
from pathlib import Path

import numpy as np


def naca4_section(m: float, p: float, t: float, n_half: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Return closed 2D NACA airfoil loop (x, z) ordered from TE -> upper -> LE -> lower -> TE."""
    beta = np.linspace(0.0, np.pi, n_half + 1)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
    )
    yc = np.zeros_like(x)
    dyc = np.zeros_like(x)
    if m > 0.0 and p > 0.0:
        front = x < p
        back = ~front
        yc[front] = (m / p**2) * (2.0 * p * x[front] - x[front] ** 2)
        dyc[front] = (2.0 * m / p**2) * (p - x[front])
        yc[back] = (m / (1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * x[back] - x[back] ** 2)
        dyc[back] = (2.0 * m / (1.0 - p) ** 2) * (p - x[back])

    th = np.arctan(dyc)
    xu, zu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, zl = x + yt * np.sin(th), yc - yt * np.cos(th)

    # Full closed loop: TE -> upper -> LE -> lower -> TE
    xs = np.concatenate([xu[::-1], xl[1:]])
    zs = np.concatenate([zu[::-1], zl[1:]])
    return xs, zs


def write_binary_stl(triangles: np.ndarray, out_path: Path) -> None:
    """Write (N, 3, 3) float triangles to a standard Binary STL file."""
    header = b"Parametric Aerospace CAD Mesh - Mohammad Abboud Alame".ljust(80, b" ")[:80]
    with out_path.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(triangles)))
        for tri in triangles:
            v0, v1, v2 = tri[0], tri[1], tri[2]
            n = np.cross(v1 - v0, v2 - v0)
            norm = float(np.linalg.norm(n))
            if norm > 1e-12:
                n = n / norm
            f.write(struct.pack(
                "<12fH",
                float(n[0]), float(n[1]), float(n[2]),
                float(v0[0]), float(v0[1]), float(v0[2]),
                float(v1[0]), float(v1[1]), float(v1[2]),
                float(v2[0]), float(v2[1]), float(v2[2]),
                0,
            ))


def build_tapered_wing() -> tuple[np.ndarray, dict]:
    """Loft a full-span 1.8 m UAV wing with sweep, taper, dihedral, and washout."""
    span = 1.80              # m
    c_root = 0.28            # m
    taper = 0.45             # c_tip / c_root
    sweep_deg = 18.0         # LE sweepback
    dihedral_deg = 4.0       # upward dihedral
    washout_deg = -3.0       # tip aerodynamic twist

    n_span_half = 10
    y_stations = np.linspace(-span / 2.0, span / 2.0, 2 * n_span_half + 1)
    rings = []

    for y in y_stations:
        eta = abs(y) / (span / 2.0)
        chord = c_root * (1.0 - (1.0 - taper) * eta)
        # Blend NACA 2412 (root) -> NACA 0010 (tip)
        m = 0.02 * (1.0 - eta)
        p = 0.40
        t = 0.12 - 0.02 * eta
        x2d, z2d = naca4_section(m, p, t, n_half=20)

        # Scale & apply washout twist around quarter-chord
        x_sc = (x2d - 0.25) * chord
        z_sc = z2d * chord
        tw = math.radians(washout_deg * eta)
        x_rot = x_sc * math.cos(tw) + z_sc * math.sin(tw) + 0.25 * chord
        z_rot = -x_sc * math.sin(tw) + z_sc * math.cos(tw)

        # Apply sweepback & dihedral
        x_3d = x_rot + abs(y) * math.tan(math.radians(sweep_deg))
        z_3d = z_rot + abs(y) * math.tan(math.radians(dihedral_deg))
        y_3d = np.full_like(x_3d, y)
        rings.append(np.column_stack([x_3d, y_3d, z_3d]))

    tris = []
    # Loft side skins
    for j in range(len(rings) - 1):
        r0, r1 = rings[j], rings[j + 1]
        for i in range(len(r0) - 1):
            tris.append([r0[i], r1[i], r1[i + 1]])
            tris.append([r0[i], r1[i + 1], r0[i + 1]])

    # Close left & right wingtip end caps
    for ring, flip in ((rings[0], True), (rings[-1], False)):
        center = np.mean(ring[:-1], axis=0)
        for i in range(len(ring) - 1):
            if flip:
                tris.append([center, ring[i + 1], ring[i]])
            else:
                tris.append([center, ring[i], ring[i + 1]])

    triangles = np.array(tris, dtype=float)
    # Center mesh around origin for 3D viewer
    centroid = triangles.reshape(-1, 3).mean(axis=0)
    triangles_centered = triangles - centroid

    wing_area = 0.5 * span * c_root * (1.0 + taper)
    aspect_ratio = (span**2) / wing_area
    mac = (2.0 / 3.0) * c_root * (1.0 + taper + taper**2) / (1.0 + taper)

    specs = {
        "name": "Tapered Swept UAV Wing (NACA 2412 → 0010)",
        "stl_file": "uav_tapered_wing.stl",
        "wingspan_m": span,
        "wing_area_m2": round(wing_area, 4),
        "aspect_ratio": round(aspect_ratio, 2),
        "mac_m": round(mac, 4),
        "taper_ratio": taper,
        "sweep_deg": sweep_deg,
        "dihedral_deg": dihedral_deg,
        "washout_deg": washout_deg,
        "triangles": len(triangles),
    }
    write_binary_stl(triangles, Path("uav_tapered_wing.stl"))
    return triangles_centered, specs


def build_von_karman_nosecone() -> tuple[np.ndarray, dict]:
    """Generate a Von Karman (LD-Haack, C=0) supersonic nosecone Binary STL."""
    length = 0.60   # m
    radius = 0.075  # m (150 mm base diameter, L/D = 4.0)
    n_x = 24
    n_th = 28

    xs = np.linspace(0.0, length, n_x)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_th + 1)
    rings = []

    for x in xs:
        phi = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * x / length)))
        r = (radius / math.sqrt(math.pi)) * math.sqrt(max(0.0, phi - 0.5 * math.sin(2.0 * phi)))
        ring = np.column_stack([
            np.full(len(thetas), x - length * 0.5),
            r * np.cos(thetas),
            r * np.sin(thetas),
        ])
        rings.append(ring)

    tris = []
    for j in range(len(rings) - 1):
        r0, r1 = rings[j], rings[j + 1]
        for i in range(n_th):
            if j == 0:
                tris.append([r0[i], r1[i + 1], r1[i]])
            else:
                tris.append([r0[i], r1[i + 1], r1[i]])
                tris.append([r0[i], r0[i + 1], r1[i + 1]])

    # Close base cap
    base_center = np.array([length * 0.5, 0.0, 0.0])
    last_ring = rings[-1]
    for i in range(n_th):
        tris.append([base_center, last_ring[i], last_ring[i + 1]])

    triangles = np.array(tris, dtype=float)
    specs = {
        "name": "Von Kármán (LD-Haack) Supersonic Nosecone",
        "stl_file": "von_karman_nosecone.stl",
        "length_m": length,
        "base_diameter_m": round(2.0 * radius, 3),
        "fineness_ratio_LD": round(length / (2.0 * radius), 2),
        "triangles": len(triangles),
    }
    write_binary_stl(triangles, Path("von_karman_nosecone.stl"))
    return triangles, specs


def build_3d_viewer_html(wing_tris: np.ndarray, wing_specs: dict, cone_tris: np.ndarray, cone_specs: dict) -> None:
    """Compile a zero-CDN interactive 3D Web CAD viewer (wing_3d_viewer.html)."""
    payload = {
        "wing": {
            "specs": wing_specs,
            "tris": np.round(wing_tris, 4).tolist(),
            "scale": 265,
        },
        "cone": {
            "specs": cone_specs,
            "tris": np.round(cone_tris, 4).tolist(),
            "scale": 580,
        },
    }
    payload_json = json.dumps(payload)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Parametric 3D Aerospace CAD / STL Viewer</title>
<style>
  :root {{ --bg:#0b1120; --panel:#111827; --border:#1f2937; --text:#f1f5f9; --muted:#94a3b8; --teal:#14b8a6; --sky:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:18px 24px; background:var(--bg); color:var(--text); font-family:'Segoe UI',Inter,Arial,sans-serif; }}
  header {{ display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:14px; }}
  h1 {{ margin:0; font-size:19px; font-weight:800; }}
  .sub {{ margin:3px 0 0 0; font-size:12px; color:var(--muted); }}
  .controls {{ display:flex; gap:8px; flex-wrap:wrap; }}
  button {{ background:#1e293b; color:#e2e8f0; border:1px solid #334155; padding:7px 13px; border-radius:7px; font-size:12px; font-weight:600; cursor:pointer; }}
  button.active {{ background:var(--teal); color:#042f2e; border-color:var(--teal); }}
  button:hover {{ border-color:var(--sky); }}
  .layout {{ display:grid; grid-template-columns:1.8fr 0.85fr; gap:16px; }}
  .viewport {{ background:radial-gradient(circle at 50% 45%, #172554 0%, #0b1120 75%); border:1px solid var(--border); border-radius:12px; position:relative; overflow:hidden; }}
  canvas {{ width:100%; height:520px; display:block; cursor:grab; }}
  canvas:active {{ cursor:grabbing; }}
  .overlay {{ position:absolute; bottom:12px; left:14px; font-size:11.5px; color:#cbd5e1; background:rgba(15,23,42,0.75); padding:5px 10px; border-radius:6px; border:1px solid #334155; }}
  .side {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; display:flex; flex-direction:column; gap:14px; }}
  .side h2 {{ margin:0; font-size:14px; color:var(--sky); border-bottom:1px solid var(--border); padding-bottom:8px; }}
  .spec-row {{ display:flex; justify-content:space-between; padding:7px 0; border-bottom:1px solid #1e293b; font-size:12.5px; }}
  .spec-row span:first-child {{ color:var(--muted); }}
  .spec-row span:last-child {{ font-family:Consolas,monospace; font-weight:700; color:#f8fafc; }}
  .note {{ font-size:11.5px; line-height:1.45; color:var(--muted); background:#0f172a; padding:10px 12px; border-radius:8px; border-left:3px solid var(--teal); }}
</style>
</head>
<body>
  <header>
    <div>
      <h1>PARAMETRIC 3D AEROSPACE CAD &amp; STL GENERATOR</h1>
      <p class="sub">Pure Python Lofted Geometry &middot; Watertight Binary STL Export &middot; Interactive 3D Viewport</p>
    </div>
    <div class="controls">
      <button id="btnWing" class="active" onclick="selectModel('wing')">3D UAV Wing (NACA)</button>
      <button id="btnCone" onclick="selectModel('cone')">Von Kármán Nosecone</button>
      <button id="btnWire" onclick="toggleWire()">Wireframe: OFF</button>
      <button id="btnSpin" onclick="toggleSpin()">Auto-Spin: OFF</button>
      <button onclick="resetView()">Reset View</button>
    </div>
  </header>

  <section class="layout">
    <div class="viewport">
      <canvas id="cv"></canvas>
      <div class="overlay">Drag to orbit 3D mesh &middot; Scroll to zoom &middot; Exports ready for SolidWorks / Fusion 360 / 3D Printing</div>
    </div>
    <aside class="side">
      <h2 id="modelTitle"></h2>
      <div id="specList"></div>
      <div class="note">
        <strong>CAD &amp; Manufacturing Ready:</strong> Both <code>uav_tapered_wing.stl</code> and <code>von_karman_nosecone.stl</code> are exported in standard watertight Binary STL format with outward unit normals for immediate CFD meshing or 3D printing.
      </div>
    </aside>
  </section>

<script>
const MODELS = {payload_json};
let currentKey = 'wing';
let wireframe = false;
let autoSpin = false;
let yaw = -0.62, pitch = 0.42, zoom = 1.0;
let dragging = false, lx = 0, ly = 0;

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');

function selectModel(key) {{
  currentKey = key;
  document.getElementById('btnWing').classList.toggle('active', key === 'wing');
  document.getElementById('btnCone').classList.toggle('active', key === 'cone');
  updateSpecs();
  render();
}}
function toggleWire() {{
  wireframe = !wireframe;
  document.getElementById('btnWire').textContent = 'Wireframe: ' + (wireframe ? 'ON' : 'OFF');
  document.getElementById('btnWire').classList.toggle('active', wireframe);
  render();
}}
function toggleSpin() {{
  autoSpin = !autoSpin;
  document.getElementById('btnSpin').textContent = 'Auto-Spin: ' + (autoSpin ? 'ON' : 'OFF');
  document.getElementById('btnSpin').classList.toggle('active', autoSpin);
  if (autoSpin) requestAnimationFrame(loop);
}}
function resetView() {{ yaw = -0.62; pitch = 0.42; zoom = 1.0; render(); }}

function updateSpecs() {{
  const s = MODELS[currentKey].specs;
  document.getElementById('modelTitle').textContent = s.name;
  const rows = Object.entries(s).filter(([k]) => k !== 'name').map(([k, v]) => {{
    const label = k.replace(/_/g, ' ').replace(/\\b\\w/g, c => c.toUpperCase());
    return `<div class="spec-row"><span>${{label}}</span><span>${{v}}</span></div>`;
  }}).join('');
  document.getElementById('specList').innerHTML = rows;
}}

function rotatePt(p) {{
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = p[0] * cy - p[1] * sy;
  const y1 = p[0] * sy + p[1] * cy;
  const z1 = p[2];
  const y2 = y1 * cp - z1 * sp;
  const z2 = y1 * sp + z1 * cp;
  return [x1, y2, z2];
}}

function render() {{
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.getBoundingClientRect();
  cv.width = rect.width * dpr; cv.height = rect.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  const m = MODELS[currentKey];
  const sc = m.scale * zoom;
  const light = [0.45, -0.55, 0.70];

  const projected = [];
  for (let i = 0; i < m.tris.length; i++) {{
    const t = m.tris[i];
    const a = rotatePt(t[0]), b = rotatePt(t[1]), c = rotatePt(t[2]);
    const ux = b[0]-a[0], uy = b[1]-a[1], uz = b[2]-a[2];
    const vx = c[0]-a[0], vy = c[1]-a[1], vz = c[2]-a[2];
    const nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    const diff = Math.abs((nx*light[0] + ny*light[1] + nz*light[2]) / nl);
    const depth = (a[1] + b[1] + c[1]) / 3;
    projected.push({{ a, b, c, depth, diff }});
  }}

  projected.sort((p, q) => p.depth - q.depth);

  for (let i = 0; i < projected.length; i++) {{
    const p = projected[i];
    const ax = W/2 + p.a[0]*sc, ay = H/2 - p.a[2]*sc;
    const bx = W/2 + p.b[0]*sc, by = H/2 - p.b[2]*sc;
    const cx = W/2 + p.c[0]*sc, cy = H/2 - p.c[2]*sc;
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.lineTo(cx, cy); ctx.closePath();
    if (!wireframe) {{
      const g = Math.round(90 + 135 * p.diff);
      const b = Math.round(135 + 115 * p.diff);
      ctx.fillStyle = `rgb(${{Math.round(18 + 38 * p.diff)}}, ${{g}}, ${{b}})`;
      ctx.fill();
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.16)';
      ctx.lineWidth = 0.5;
      ctx.stroke();
    }} else {{
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.65)';
      ctx.lineWidth = 0.7;
      ctx.stroke();
    }}
  }}
}}

function loop() {{
  if (!autoSpin) return;
  yaw += 0.012;
  render();
  requestAnimationFrame(loop);
}}

cv.addEventListener('mousedown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  yaw += (e.clientX - lx) * 0.008;
  pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY;
  render();
}});
cv.addEventListener('wheel', e => {{
  e.preventDefault();
  zoom = Math.max(0.45, Math.min(2.4, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
  render();
}}, {{ passive: false }});
window.addEventListener('resize', render);

updateSpecs();
render();
</script>
</body>
</html>
"""
    Path("wing_3d_viewer.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    w_tris, w_specs = build_tapered_wing()
    c_tris, c_specs = build_von_karman_nosecone()
    build_3d_viewer_html(w_tris, w_specs, c_tris, c_specs)
    print(json.dumps({"wing": w_specs, "nosecone": c_specs}, indent=2))
    print("Generated uav_tapered_wing.stl, von_karman_nosecone.stl, and wing_3d_viewer.html!")