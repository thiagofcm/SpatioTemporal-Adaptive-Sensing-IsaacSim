"""Isaac Sim (RTX) LiDAR point-of-view video of a recorded spatiotemporal (STS) evaluation episode, with the sections.

The scene is rebuilt from the episode folder only (as Navigation/scripts/replay_episode_isaac.py: walls / baffles, goal,
moving obstacles at their RECORDED poses; no policy, no physics) and rendered by a camera placed at the LiDAR's pose at
every control step (trajectory pose + mount offset / pitch; base pitch / roll are not recorded per step, < 5 mm against
the recorded scan origins). Overlay, drawn with the camera's own intrinsics / pose:
  * outside the LiDAR field of view the image is dimmed
  * the sections (vertical bands of the range image, their azimuth limits projected through the mount pitch) separated
    by thin dividers; a section that is holding an older scan is veiled; a section that acquires a scan at this step
    is outlined (fading over the next steps)
  * the composite point cloud the navigation policy receives (each section = the scan it last accepted, drawn at the
    world points where it was measured), coloured by range (--no_points to hide it)
  * one label per section: name, rate in force, held age / scan, and the newly selected rate while it is pending
    (lidar.npz row_section_hz_in_force / row_section_hz_selected)

    bin/isaacrun -g <gpu> -- python AdaptiveSensing/scripts/spatiotemporal/render_sections_pov_isaac.py --headless \
        --enable_cameras <eval_dir>/episode_0012            # -> episode_0012/episode_0012_sections_isaac_pov.mp4

One frame per control step (5 Hz) + 1.5 s hold, --speed 2 by default (as the other episode videos).
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))

p = argparse.ArgumentParser()
p.add_argument("episode_dir")
p.add_argument("--speed", type=float, default=2.0)
p.add_argument("--res", type=int, nargs=2, default=(1600, 900), help="width height")
p.add_argument("--hfov", type=float, default=66.0, help="camera horizontal field of view (deg)")
p.add_argument("--renders_per_frame", type=int, default=3)
p.add_argument("--no_points", dest="points", action="store_false", help="do not draw the point cloud")
p.add_argument("--point_px", type=float, default=2.2)
p.add_argument("--depth_max", type=float, default=8.0, help="range colour scale (m)")
p.add_argument("--max_frames", type=int, default=None)
p.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import cv2  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf  # noqa: E402

import episode_data as ED  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim.utils import get_current_stage  # noqa: E402
from make_video import ffmpeg_path  # noqa: E402

ep_dir = os.path.abspath(args.episode_dir)
ep = ED.load_episode(ep_dir)
meta, geo, T, O, L = ep["meta"], ep["geometry"], ep["traj"], ep["obstacles"], ep["lidar"]
if "row_section_scan_index" not in L:
    raise SystemExit("not a section-gated (STS) recording: lidar.npz has no row_section_scan_index")
H = meta.get("geometry_heights_m", {})
dt = float(meta["control"]["control_dt_s"])
n = int(meta["n_steps"])
frames = n + 1 + int(1.5 / dt)
if args.max_frames:
    frames = min(frames, args.max_frames)
name = os.path.basename(ep_dir.rstrip("/"))
out = args.out or os.path.join(ep_dir, f"{name}_sections_isaac_pov.mp4")
dev = args.device

# ------------------------------------------------------------------------------------------------ sections
names = [str(x) for x in L["section_names"]]
NS = len(names)
rs, az_r, el_r = L["ray_section"], L["azimuth_deg"], L["elevation_deg"]
span = [(float(az_r[rs == s].min()), float(az_r[rs == s].max())) for s in range(NS)]
EDGES = [max(span[0])] + [0.5 * (min(span[s]) + max(span[s + 1])) for s in range(NS - 1)] + [min(span[-1])]
EL0, EL1 = float(el_r.min()), float(el_r.max())
ACQ = np.zeros((n + 1, NS), bool)
keep = L["scan_step"] <= n
ACQ[L["scan_step"][keep]] = L["scan_sections"][keep]
ACQ[0] = False
RATES = (np.asarray(L["row_section_hz_in_force"], float), np.asarray(L["row_section_hz_selected"], float)) \
    if "row_section_hz_in_force" in L else None
SEC_RGB = [(66, 135, 245), (245, 166, 35), (232, 72, 85), (140, 86, 75), (227, 119, 194)]
ACCENT = (255, 255, 255)
FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
F_B = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"), 24)
F_R = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans.ttf"), 20)
F_S = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans.ttf"), 18)
CMAP = matplotlib.colormaps["turbo"]


def rot_rpy(rpy_deg):
    r, p_, y = np.radians(rpy_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p_), 0, math.sin(p_)], [0, 1, 0], [-math.sin(p_), 0, math.cos(p_)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


R_MOUNT = rot_rpy(L["mount_rpy_deg"])
MOUNT = np.asarray(L["mount_offset_xyz"], float)


def sensor_pose(row):
    x, y, yaw = float(T["x"][row]), float(T["y"][row]), float(T["yaw"][row])
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.array([x, y, 0.0]) + Rz @ MOUNT, Rz @ R_MOUNT


def mat_to_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [w, x, y, z]


def sdir(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


# ------------------------------------------------------------------------------------------------ scene
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device=dev, use_fabric=False,
                                                          render=sim_utils.RenderCfg(rendering_mode="quality")))
stage = get_current_stage()
sim_utils.GroundPlaneCfg(color=(0.32, 0.33, 0.35)).func("/World/ground", sim_utils.GroundPlaneCfg(color=(0.32, 0.33, 0.35)))
dome = sim_utils.DomeLightCfg(intensity=900.0, color=(0.95, 0.97, 1.0))
dome.func("/World/dome", dome)
sun = sim_utils.DistantLightCfg(intensity=2200.0, angle=1.0)
sun.func("/World/sun", sun, orientation=(0.88, 0.25, 0.25, 0.30))


def yaw_quat(yaw):
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


for i, w in enumerate(geo["walls"]):
    baffle = w.get("name", "").startswith("Z")
    h = float(H.get("baffle" if baffle else "wall", 0.6))
    c = sim_utils.CuboidCfg(size=(w["length"], w["thickness"], h), visual_material=sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.92, 0.55, 0.18) if baffle else (0.78, 0.78, 0.80), roughness=0.7))
    c.func(f"/World/walls/w{i:02d}", c, translation=(w["cx"], w["cy"], h / 2), orientation=yaw_quat(w["yaw"]))
g = meta["goal"]
gc = sim_utils.CylinderCfg(radius=float(meta["terminations"]["goal_tolerance_m"]), height=0.004, axis="Z",
                           visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.75, 0.25), opacity=0.8))
gc.func("/World/goal", gc, translation=(g["x"], g["y"], 0.002))
obst_paths = []
h_ob = float(H.get("moving_obstacle", 0.5))
for j in range(len(O["ids"])):
    if not bool(O["active"][j]):
        continue
    oc = sim_utils.CylinderCfg(radius=float(O["radius"][j]), height=h_ob, axis="Z",
                               visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.30, 0.75), roughness=0.5))
    path = f"/World/obstacles/{O['ids'][j]}"
    oc.func(path, oc, translation=(float(O["x"][0, j]), float(O["y"][0, j]), h_ob / 2))
    obst_paths.append((j, path))


def set_pose(path, x, y, z):
    stage.GetPrimAtPath(path).GetAttribute("xformOp:translate").Set(Gf.Vec3d(x, y, z))


W_, H_ = args.res
ha = 20.955
cam = Camera(CameraCfg(prim_path="/World/cam_lidar", height=H_, width=W_, data_types=["rgb"],
                       update_latest_camera_pose=True,
                       spawn=sim_utils.PinholeCameraCfg(focal_length=(ha / 2) / math.tan(math.radians(args.hfov / 2)),
                                                        horizontal_aperture=ha, vertical_aperture=ha * H_ / W_,
                                                        clipping_range=(0.03, 50.0))))
t0 = time.time()
sim.reset()
tt = lambda v: torch.tensor([v], dtype=torch.float32, device=dev)  # noqa: E731


def place(k):
    r = min(k, n)
    for j, path in obst_paths:
        rr = min(r, O["x"].shape[0] - 1)
        while rr > 0 and not np.isfinite(O["x"][rr, j]):
            rr -= 1
        set_pose(path, float(O["x"][rr, j]), float(O["y"][rr, j]), h_ob / 2)
    o, R = sensor_pose(r)
    cam.set_world_poses(tt(list(o)), tt(mat_to_quat(R)), convention="world")
    return r, o, R


def project(P):
    """World points (N, 3) -> pixel (u, v) and camera depth z (ROS optical frame)."""
    K = cam.data.intrinsic_matrices[0].cpu().numpy()
    pos = cam.data.pos_w[0].cpu().numpy()
    q = cam.data.quat_w_ros[0].cpu().numpy()
    w, x, y, z = q
    Rc = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    pc = (P - pos) @ Rc
    zc = np.maximum(pc[:, 2], 1e-6)
    return np.c_[K[0, 0] * pc[:, 0] / zc + K[0, 2], K[1, 1] * pc[:, 1] / zc + K[1, 2]], pc[:, 2]


def band_polygon(o, R, az_hi, az_lo, n_=40):
    """Pixel outline of the (azimuth, elevation) box [az_lo, az_hi] x [EL0, EL1] (sensor frame)."""
    a = np.linspace(az_hi, az_lo, n_)
    e = np.linspace(EL0, EL1, n_)
    edge = np.r_[np.c_[a, np.full(n_, EL1)], np.c_[np.full(n_, az_lo), e[::-1]],
                 np.c_[a[::-1], np.full(n_, EL0)], np.c_[np.full(n_, az_hi), e]]
    uv, _ = project(o + 5.0 * sdir(edge[:, 0], edge[:, 1]) @ R.T)
    return uv


def section_points(row):
    P, Rg, Sx = [], [], []
    for s in range(NS):
        sc = ED.lidar_scan(ep, int(L["row_section_scan_index"][row, s]))
        m = (rs == s) & sc["hit"]
        P.append(sc["points"][m]); Rg.append(sc["ranges"][m]); Sx.append(np.full(int(m.sum()), s))
    return np.concatenate(P), np.concatenate(Rg), np.concatenate(Sx)


def hz(v):
    return "–" if v is None or not np.isfinite(v) else f"{v:g} Hz"


def chip(d, xy, text, fill, font, pad=(10, 5), anchor="mm", fg=(255, 255, 255)):
    x0, y0, x1, y1 = d.textbbox(xy, text, font=font, anchor=anchor)
    d.rounded_rectangle((x0 - pad[0], y0 - pad[1], x1 + pad[0], y1 + pad[1]), radius=(y1 - y0 + 2 * pad[1]) // 2,
                        fill=fill)
    d.text(xy, text, font=font, fill=fg, anchor=anchor)


def compose(img, row, o, R, done):
    h, w = img.shape[:2]
    rr = min(row, n - 1) if n > 0 else 0
    polys = [band_polygon(o, R, EDGES[s], EDGES[s + 1]) for s in range(NS)]
    fov = band_polygon(o, R, EDGES[0], EDGES[-1])
    # dim outside the LiDAR field of view
    m_fov = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m_fov, [np.round(fov).astype(np.int32)], 1)
    base = img.astype(np.float32)
    grey = base.mean(2, keepdims=True)
    dim = 0.62 * (0.8 * base + 0.2 * grey)
    out_ = np.where(m_fov[..., None] > 0, base, dim)
    # veil the sections that are holding an older scan
    info = []
    for s in range(NS):
        sc = int(L["row_section_scan_index"][row, s])
        fresh = bool(ACQ[row, s]) and row < n
        since = row - int(L["scan_step"][sc])
        age = float(T["t_sim"][row]) - float(L["scan_t_sim"][sc])
        info.append((fresh, since, age))
        if not fresh:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(polys[s]).astype(np.int32)], 1)
            veil = 0.80 * out_ + 0.20 * np.array([30, 34, 48], np.float32)
            out_ = np.where(m[..., None] > 0, veil, out_)
    img = np.clip(out_, 0, 255).astype(np.uint8)
    # point cloud (composite observation), far to near; held sections fainter than the ones scanned at this step
    if args.points:
        P, Rg, Sx = section_points(row)
        uv, z = project(P)
        ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        sh = 4                                                       # sub-pixel precision (cv2 shift)
        for fresh_pass in (False, True):
            sel_s = [s for s in range(NS) if info[s][0] == fresh_pass]
            idx = np.nonzero(ok & np.isin(Sx, sel_s))[0]
            if not len(idx):
                continue
            idx = idx[np.argsort(-z[idx])]
            col = (CMAP(np.clip(Rg[idx] / args.depth_max, 0, 1))[:, :3] * 255).astype(int)
            lay = img.copy()
            for i, c in zip(idx, col):
                cv2.circle(lay, (int(uv[i, 0] * 2 ** sh), int(uv[i, 1] * 2 ** sh)), int(args.point_px * 2 ** sh),
                           (int(c[0]), int(c[1]), int(c[2])), -1, cv2.LINE_AA, sh)
            a = 0.95 if fresh_pass else 0.5
            img = cv2.addWeighted(lay, a, img, 1 - a, 0)
    # dividers, FoV outline and acquisition outlines
    lay = img.copy()
    cv2.polylines(lay, [np.round(fov).astype(np.int32)], True, (235, 235, 235), 2, cv2.LINE_AA)
    for s in range(1, NS):
        e = np.linspace(EL0, EL1, 30)
        uv, _ = project(o + 5.0 * sdir(np.full(30, EDGES[s]), e) @ R.T)
        cv2.polylines(lay, [np.round(uv).astype(np.int32)], False, (235, 235, 235), 2, cv2.LINE_AA)
    img = cv2.addWeighted(lay, 0.7, img, 0.3, 0)
    for s, (fresh, since, _) in enumerate(info):
        a = {0: 1.0, 1: 0.55, 2: 0.25}.get(since, 0.0) if since >= 0 and ACQ[row - since, s] else 0.0
        if a > 0:
            lay = img.copy()
            cv2.polylines(lay, [np.round(polys[s]).astype(np.int32)], True, SEC_RGB[s % 5], 5, cv2.LINE_AA)
            img = cv2.addWeighted(lay, a, img, 1 - a, 0)
    # labels
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil, "RGBA")
    # band tabs: a thin strip in the section colour along the top edge of every band
    for s in range(NS):
        e = np.linspace(EDGES[s], EDGES[s + 1], 30)
        uv, _ = project(o + 5.0 * sdir(e, np.full(30, EL1)) @ R.T)
        d.line([tuple(p_) for p_ in uv], fill=SEC_RGB[s % 5] + (255,), width=7)
    # section cards (top of the frame, left to right = left to right in the image)
    cw_, ch_, gap = 250, 92, 18
    x0 = (w - NS * cw_ - (NS - 1) * gap) / 2
    for s, (fresh, since, age) in enumerate(info):
        f = sel = None
        if RATES is not None:
            f, sel = RATES[0][rr, s], RATES[1][rr, s]
        cx0, cy0 = x0 + s * (cw_ + gap), 20
        d.rounded_rectangle((cx0, cy0, cx0 + cw_, cy0 + ch_), radius=14, fill=(18, 20, 28, 175))
        d.rounded_rectangle((cx0, cy0, cx0 + 8, cy0 + ch_), radius=4, fill=SEC_RGB[s % 5] + (255,))
        d.text((cx0 + 22, cy0 + 14), names[s].upper(), font=F_S, fill=SEC_RGB[s % 5] + (255,), anchor="la")
        d.text((cx0 + 22, cy0 + 40), hz(f), font=F_B, fill=(255, 255, 255, 255), anchor="la")
        if fresh:
            chip(d, (cx0 + cw_ - 16, cy0 + 26), "SCAN", (255, 255, 255, 240), F_S, pad=(9, 3), anchor="rm",
                 fg=(18, 20, 28))
        else:
            d.text((cx0 + cw_ - 16, cy0 + 26), f"held {age:.1f} s", font=F_S, fill=(200, 204, 214, 255), anchor="rm")
        if sel is not None and np.isfinite(sel) and np.isfinite(f) and sel != f:
            d.text((cx0 + cw_ - 16, cy0 + 62), f"next {sel:g} Hz", font=F_S, fill=(200, 204, 214, 255), anchor="rm")
    tsec = float(T["t_sim"][row])
    fc = meta.get("section_gate", {}).get("frame_cost")
    foot = "  ·  ".join([meta.get("exp_id", "").split("_")[0]] + ([f"frame cost {fc:g}"] if fc is not None else [])
                        + [f"episode {int(meta['episode_index'])}", f"t {tsec:4.1f} s", f"{args.speed:g}x"])
    d.text((22, h - 22), foot, font=F_R, fill=(255, 255, 255, 230), anchor="ls", stroke_width=2,
           stroke_fill=(0, 0, 0, 160))
    if done:
        chip(d, (w - 22, h - 30), meta["outcome"].upper().replace("_", " "),
             (46, 160, 67, 235) if meta["outcome"] == "success" else (200, 50, 50, 235), F_B, anchor="rm")
    return np.asarray(pil)


for _ in range(40):                                                  # warm-up: shaders, RTX accumulation
    place(0)
    sim.step(render=True)
cam.update(0.0)
print(f"[SECTIONS-POV] setup {time.time() - t0:.0f} s; rendering {frames} frames", flush=True)
tmp = tempfile.mkdtemp(prefix="sections_pov_isaac_")
t1 = time.time()
try:
    for k in range(frames):
        r, o, R = place(k)
        for _ in range(args.renders_per_frame):
            sim.step(render=True)
        cam.update(dt)
        img = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
        img = compose(img, r, o, R, k >= n)
        cv2.imwrite(os.path.join(tmp, f"f{k:05d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if k % 25 == 0:
            print(f"[SECTIONS-POV] frame {k}/{frames}  {time.time() - t1:.0f} s", flush=True)
    subprocess.run([ffmpeg_path(), "-y", "-loglevel", "error", "-framerate", f"{args.speed / dt:g}", "-i",
                    os.path.join(tmp, "f%05d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-crf", "18", out], check=True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print(f"[SECTIONS-POV] {out} ({frames} frames, {time.time() - t1:.0f} s)", flush=True)
os._exit(0)
