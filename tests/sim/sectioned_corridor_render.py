"""RTX images of the simulated sectioned corridor (the running env itself, not a replay): an overview of all envs and,
for every structural configuration, an oblique and a top view of one env holding it (reset rounds until every
configuration has appeared). Lights are added to the env's scene config; the camera is a standalone sensor.

    isaacrun -g <gpu> -- python tests/sim/sectioned_corridor_render.py --headless --enable_cameras [--num_envs 16]

Writes <out>/overview.png, <out>/layouts_oblique.png, <out>/layouts_top.png, <out>/views/<layout id>_{oblique,top}.png.
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
p = argparse.ArgumentParser()
p.add_argument("--num_envs", type=int, default=16)
p.add_argument("--seed", type=int, default=7)
p.add_argument("--max_rounds", type=int, default=40)
p.add_argument("--out", default=os.path.join(ROOT, "tests", "sim", "results", "sectioned_corridor", "renders"))
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import st_nav.tasks.nav2d  # noqa: E402,F401
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from st_nav.scenes.sectioned.geometry import enumerate_keys  # noqa: E402
from st_nav.tasks.nav2d.sectioned_corridor_lidar3d_cfg import SectionedCorridorLidar3DEnvCfg  # noqa: E402

os.makedirs(os.path.join(args.out, "views"), exist_ok=True)
cfg = SectionedCorridorLidar3DEnvCfg()
cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, args.seed
cfg.scene.light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1200.0, color=(0.95, 0.97, 1.0)))
cfg.scene.sun = AssetBaseCfg(prim_path="/World/sun", spawn=sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0),
                             init_state=AssetBaseCfg.InitialStateCfg(rot=(0.88, 0.25, 0.25, 0.30)))
W, H = 1600, 900
genv = gym.make("STNav-TB4-SectionedCorridor-Lidar3D-v0", cfg=cfg)
# camera outside the env's scene (a global sensor inside it would be reset with per-env indices); created after the
# simulation started, so its PLAY-event initialization is triggered explicitly
cam = Camera(CameraCfg(prim_path="/World/cam_val", height=H, width=W, data_types=["rgb"],
                       spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 200.0))))
cam._initialize_callback(None)
_IM = torch.inference_mode()
_IM.__enter__()
u = genv.unwrapped
corr, N, dev = u.corr, u.num_envs, u.device
genv.reset()


def settle():
    u.scene.write_data_to_sim()
    u.sim.step(render=False)
    u.scene.update(u.physics_dt)


def shot(eye, tgt, n_render=6):
    cam.set_world_poses_from_view(torch.tensor([eye], dtype=torch.float32, device=dev),
                                  torch.tensor([tgt], dtype=torch.float32, device=dev))
    for _ in range(n_render):
        u.sim.render()
    cam.update(0.0, force_recompute=True)
    return cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)


def label(img, text, size=34):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    d.rectangle([0, 0, W, size + 18], fill=(20, 22, 26))
    d.text((14, 8), text, fill=(240, 240, 240), font=font)
    return im


settle()
org = corr.origins.cpu().numpy()
c = org.mean(0)
span = max(np.ptp(org[:, 0]) + 7.0, (np.ptp(org[:, 1]) + 3.0) * 16 / 9)
img = shot([c[0], c[1] - 0.25 * span, 0.95 * span], [c[0], c[1], 0.0])
label(img, f"{N} simulated envs (sectioned corridor), reset layouts").save(os.path.join(args.out, "overview.png"))
print("overview", flush=True)

keys = [k.id for k in enumerate_keys(corr.layout)]
done = {}
for r in range(args.max_rounds):
    ids = corr.layout_ids()
    for e, kid in enumerate(ids):
        if kid in done:
            continue
        o = org[e]
        ob = shot([o[0] - 4.3, o[1] - 2.3, 2.7], [o[0] + 0.4, o[1], 0.0])
        tp = shot([o[0], o[1] - 0.6, 6.3], [o[0], o[1], 0.0])
        done[kid] = (label(ob, f"{kid}  (env {e}, episode {int(corr.episode_count[e])})"),
                     label(tp, f"{kid}  (env {e}, top view)"))
        done[kid][0].save(os.path.join(args.out, "views", f"{kid}_oblique.png"))
        done[kid][1].save(os.path.join(args.out, "views", f"{kid}_top.png"))
        print("captured", kid, flush=True)
    if len(done) == len(keys):
        break
    u._reset_idx(torch.arange(N, device=dev))
    settle()


def grid(images, path, cols=2, scale=0.5):
    w, h = int(W * scale), int(H * scale)
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for i, im in enumerate(images):
        sheet.paste(im.resize((w, h)), ((i % cols) * w, (i // cols) * h))
    sheet.save(path)


grid([done[k][0] for k in keys if k in done], os.path.join(args.out, "layouts_oblique.png"))
grid([done[k][1] for k in keys if k in done], os.path.join(args.out, "layouts_top.png"))
print(f"captured {len(done)}/{len(keys)} configurations", flush=True)
os._exit(0)
