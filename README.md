# Parametric 3D Aerospace CAD & STL Generator

A pure-Python (`NumPy`) parametric 3D aerospace geometry generator that lofts watertight **Binary `.stl`** meshes with outward unit normals—ready for SolidWorks, Fusion 360, CFD meshing, or 3D printing—and exports a zero-dependency interactive 3D Web CAD viewer.

**[Launch Live Interactive 3D CAD Viewer](https://mohammadalameweb.github.io/parametric-3d-wing-stl/wing_3d_viewer.html)**

## Interactive 3D Viewport Previews

### Tapered Swept UAV Wing (NACA 2412 → 0010)
<img src="drone%20preview.png" alt="Tapered Swept UAV Wing 3D Preview" width="100%">

### Von Kármán (LD-Haack) Supersonic Nosecone
<img src="nosecone%20preview.png" alt="Von Kármán Supersonic Nosecone 3D Preview" width="100%">

## Generated Geometry Specifications

### 1. Tapered Swept UAV Wing (`uav_tapered_wing.stl`)
| Parameter | Value |
| :--- | :--- |
| Airfoil Loft | NACA 2412 (Root) → NACA 0010 (Tip) |
| Wingspan ($b$) | `1.8 m` |
| Wing Planform Area ($S$) | `0.3654 m²` |
| Aspect Ratio ($AR$) | `8.87` |
| Mean Aerodynamic Chord (MAC) | `0.2127 m` |
| Taper Ratio ($\lambda$) | `0.45` |
| Quarter-Chord Sweep ($\Lambda$) | `18.0°` |
| Dihedral ($\Gamma$) | `4.0°` |
| Geometric Washout (Twist) | `-3.0°` |
| Mesh Resolution | `1,680` triangles (watertight Binary STL) |

### 2. Von Kármán Supersonic Nosecone (`von_karman_nosecone.stl`)
| Parameter | Value |
| :--- | :--- |
| Profile | LD-Haack / Von Kármán ($C = 0$) |
| Length ($L$) | `0.6 m` |
| Base Diameter ($D$) | `0.15 m` |
| Fineness Ratio ($L/D$) | `4.0` |
| Mesh Resolution | `1,288` triangles (watertight Binary STL) |

## Quick Start

```bash
pip install numpy
python wing_stl_generator.py
