"""
Run WiLoR on a video (or image directory) and store all hand reconstructions in one HDF5 file.

    python process.py -i video.mp4 -o wilor_hands.h5
    python process.py -i video.mp4 -o wilor_hands.h5 --viz_only --viz_dir viz/

Hands are detected independently per frame (YOLO, handedness = detector class); there is no
tracking or identity association across frames.

Output schema (version 2.0)
---------------------------
attrs:    video_name, fps, num_frames, resolution (w, h), focal_length, img_size, bbox_shape,
          rescale_factor, num_betas, schema_version
datasets (Nd = number of detections, sorted by frame):
    right      [Nd]          bool, True = right hand
    img_idx    [Nd]          int32, frame index of each detection
    frame_idx  [T, 2]        int32, per frame (first detection index, count); (-1, 0) if none
    cam        [Nd, 3]       crop camera (s, tx, ty); tx sign-flipped for left hands
    kpts_2d    [Nd, 21, 2]   OpenPose-ordered joints in full-image pixels
    kpts_3d    [Nd, 21, 3]   MANO joints in the canonical (right) hand frame
    bboxes     [Nd, 4]       detector boxes (x1, y1, x2, y2) in pixels
    mano/global_orient [Nd, 1, 3, 3], mano/hand_pose [Nd, 15, 3, 3], mano/betas [Nd, 10]

Full-image camera translation: ``cam_crop_to_full(cam, box_center, box_size, img_size,
focal_length / img_size * max(w, h))``; mirror x of vertices/joints for left hands.

Changes from 1.0: ``kpts_2d`` was in crop-normalised coordinates (and wrong for left hands);
``fps`` is a float (was truncated to int).
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import h5py
import numpy as np
import torch
from tqdm import tqdm

from wilor.datasets.utils import expand_to_aspect_ratio_batch
from wilor.datasets.vitdet_dataset import ViTDetDataset
from wilor.models import load_wilor
from wilor.models.mano_wrapper import MANO
from wilor.utils import recursive_to
from wilor.utils.renderer import Renderer, cam_crop_to_full

SCHEMA_VERSION = "2.0"
LIGHT_PURPLE = (0.25098039, 0.274117647, 0.65882353)
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}

SCHEMA_META = {
    "video_name": str,
    "fps": float,
    "num_frames": int,
    "resolution": tuple,
    "focal_length": float,
    "img_size": int,
    "bbox_shape": tuple,
    "rescale_factor": float,
    "num_betas": int,
    "schema_version": str,
}
SCHEMA_DATA = {
    "right": bool,
    "img_idx": np.int32,
    "frame_idx": np.int32,
    "cam": np.float32,
    "kpts_2d": np.float32,
    "kpts_3d": np.float32,
    "bboxes": np.float32,
}
SCHEMA_MANO = {
    "global_orient": np.float32,
    "hand_pose": np.float32,
    "betas": np.float32,
}


# ---------------------------------------------------------------------------
# Frame sources
# ---------------------------------------------------------------------------

def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_SUFFIXES


def iter_frames(path: Path) -> Iterator[np.ndarray]:
    """Yield BGR frames of a video (decoded sequentially) or of a sorted image directory."""
    if path.is_dir():
        for img_path in sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
            img = cv2.imread(str(img_path))
            if img is None:
                raise ValueError(f"Could not read image {img_path}")
            yield img
    elif is_video(path):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video {path}")
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                yield img
        finally:
            cap.release()
    else:
        raise ValueError(f"{path} is neither a directory nor a video ({sorted(VIDEO_SUFFIXES)})")


def frame_source_info(path: Path) -> Tuple[float, int]:
    """(fps, approximate frame count); fps is -1 for image sequences."""
    if path.is_dir():
        return -1.0, sum(1 for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    cap = cv2.VideoCapture(str(path))
    fps, n = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n


def batched(it: Iterator, n: int) -> Iterator[List]:
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def full_image_cameras(cam: np.ndarray, bboxes: np.ndarray, meta: Dict,
                       img_w: int, img_h: int) -> Tuple[np.ndarray, float]:
    """Camera translation in full-image space for every detection, and the focal length."""
    bboxes = np.asarray(bboxes, dtype=np.float32)
    box_center = (bboxes[:, :2] + bboxes[:, 2:4]) / 2.0
    scale = meta["rescale_factor"] * (bboxes[:, 2:4] - bboxes[:, :2]) / 200.0
    box_size = expand_to_aspect_ratio_batch(scale * 200, target_aspect_ratio=meta["bbox_shape"]).max(1)
    focal = float(meta["focal_length"]) / float(meta["img_size"]) * max(img_w, img_h)
    img_size = torch.tensor([[img_w, img_h]], dtype=torch.float32).repeat(len(cam), 1)
    cam_t = cam_crop_to_full(torch.from_numpy(np.asarray(cam, dtype=np.float32)),
                             torch.from_numpy(box_center), torch.from_numpy(box_size),
                             img_size, focal)
    return cam_t.numpy(), focal


def project_to_image(points: np.ndarray, right: np.ndarray, cam_t: np.ndarray,
                     focal: float, img_w: int, img_h: int) -> np.ndarray:
    """Project canonical MANO points (N, K, 3) to full-image pixels, mirroring left hands."""
    pts = points.copy()
    pts[~right, :, 0] *= -1
    pts = pts + cam_t[:, None, :]
    u = focal * pts[..., 0] / (pts[..., 2] + 1e-9) + img_w / 2.0
    v = focal * pts[..., 1] / (pts[..., 2] + 1e-9) + img_h / 2.0
    return np.stack([u, v], axis=-1)


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def load_models(checkpoint: str, cfg: str, detector_path: str, mano_data_dir: str,
                device: torch.device, fast: bool = False):
    from ultralytics import YOLO

    model, model_cfg = load_wilor(checkpoint_path=checkpoint, cfg_path=cfg,
                                  mano_data_dir=mano_data_dir)
    if fast:
        # FP16 and dropping 5 ViT blocks (as in demo.py --fast); slightly changes outputs
        model = model.half()
        model.backbone.skip_blocks = True
    model = model.to(device).eval()
    detector = YOLO(detector_path).to(device)
    return model, model_cfg, detector


@torch.no_grad()
def process_single_video(
    video_or_dir_path: str,
    model,
    model_cfg,
    detector,
    device: torch.device,
    rescale_factor: float = 2.0,
    det_conf: float = 0.3,
    img_batch_size: int = 16,
    det_batch_size: int = 32,
    fast: bool = False,
) -> Dict:
    path = Path(video_or_dir_path).resolve()
    fps, approx_frames = frame_source_info(path)

    meta = {
        "video_name": path.name,
        "fps": fps,
        "focal_length": float(model_cfg.EXTRA.FOCAL_LENGTH),
        "img_size": int(model_cfg.MODEL.IMAGE_SIZE),
        "bbox_shape": tuple(model_cfg.MODEL.get("BBOX_SHAPE", None) or ()),
        "rescale_factor": rescale_factor,
        "num_betas": int(model.mano.num_betas),
    }

    chunks = {k: [] for k in ("right", "img_idx", "bboxes", "cam", "kpts_3d",
                              "global_orient", "hand_pose", "betas")}
    num_frames, resolution = 0, None

    for imgs in tqdm(batched(iter_frames(path), img_batch_size), desc=path.name,
                     total=-(-approx_frames // img_batch_size), leave=False):
        if resolution is None:
            resolution = (imgs[0].shape[1], imgs[0].shape[0])
        first_frame = num_frames
        num_frames += len(imgs)

        boxes, right, local_idx = [], [], []
        for i, det in enumerate(detector(imgs, conf=det_conf, verbose=False)):
            if len(det.boxes) == 0:
                continue
            boxes.append(det.boxes.xyxy.cpu().numpy())
            right.append(det.boxes.cls.cpu().numpy())
            local_idx.append(np.full(len(det.boxes), i))
        if not boxes:
            continue
        boxes = np.concatenate(boxes).astype(np.float32)
        right = np.concatenate(right).astype(bool)
        local_idx = np.concatenate(local_idx)

        dataset = ViTDetDataset(model_cfg, imgs, boxes, right.astype(np.float32),
                                rescale_factor=rescale_factor, fp16=fast, img_idx=local_idx)
        loader = torch.utils.data.DataLoader(dataset, batch_size=det_batch_size,
                                             shuffle=False, num_workers=0)
        for batch in loader:
            batch = recursive_to(batch, device)
            out = model(batch, output_mano=True)
            pred_cam = out["pred_cam"].float().clone()
            pred_cam[:, 1] *= 2 * batch["right"].float() - 1  # un-flip tx for left hands
            params = out["pred_mano_params"]
            chunks["cam"].append(pred_cam.cpu().numpy())
            chunks["kpts_3d"].append(out["pred_keypoints_3d"].float().cpu().numpy())
            for k in ("global_orient", "hand_pose", "betas"):
                chunks[k].append(params[k].float().cpu().numpy())

        chunks["right"].append(right)
        chunks["img_idx"].append((first_frame + local_idx).astype(np.int32))
        chunks["bboxes"].append(boxes)

    if num_frames == 0:
        raise ValueError(f"No frames read from {path}")

    n_betas = meta["num_betas"]
    empty_shapes = {"right": (0,), "img_idx": (0,), "bboxes": (0, 4), "cam": (0, 3),
                    "kpts_3d": (0, 21, 3), "global_orient": (0, 1, 3, 3),
                    "hand_pose": (0, 15, 3, 3), "betas": (0, n_betas)}
    data = {k: (np.concatenate(v) if v else np.zeros(empty_shapes[k], dtype=np.float32))
            for k, v in chunks.items()}
    data["right"] = data["right"].astype(bool)
    data["img_idx"] = data["img_idx"].astype(np.int32)

    img_w, img_h = resolution
    if len(data["cam"]):
        cam_t, focal = full_image_cameras(data["cam"], data["bboxes"], meta, img_w, img_h)
        kpts_2d = project_to_image(data["kpts_3d"], data["right"], cam_t, focal, img_w, img_h)
    else:
        kpts_2d = np.zeros((0, 21, 2), dtype=np.float32)

    counts = np.bincount(data["img_idx"], minlength=num_frames)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    frame_idx = np.stack([np.where(counts > 0, starts, -1), counts], axis=1).astype(np.int32)

    meta.update(num_frames=num_frames, resolution=resolution)
    return {
        "meta": meta,
        "right": data["right"],
        "img_idx": data["img_idx"],
        "frame_idx": frame_idx,
        "cam": data["cam"],
        "kpts_2d": kpts_2d,
        "kpts_3d": data["kpts_3d"],
        "bboxes": data["bboxes"],
        "mano": {k: data[k] for k in SCHEMA_MANO},
    }


# ---------------------------------------------------------------------------
# HDF5 IO
# ---------------------------------------------------------------------------

def save_output(output: Dict, output_path: str):
    meta = dict(output["meta"], schema_version=SCHEMA_VERSION)
    missing = [k for k in SCHEMA_META if k not in meta] + \
              [k for k in SCHEMA_DATA if k not in output] + \
              [k for k in SCHEMA_MANO if k not in output["mano"]]
    assert not missing, f"Output is missing keys: {missing}"

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, "w") as hf:
        for key, dtype in SCHEMA_META.items():
            hf.attrs[key] = dtype(meta[key])
        for key, dtype in SCHEMA_DATA.items():
            hf.create_dataset(key, data=np.asarray(output[key], dtype=dtype),
                              compression="gzip", compression_opts=4)
        mano_group = hf.create_group("mano")
        for key, dtype in SCHEMA_MANO.items():
            mano_group.create_dataset(key, data=np.asarray(output["mano"][key], dtype=dtype),
                                      compression="gzip", compression_opts=4)


def load_output(output_path: str, frames: Optional[List[int]] = None) -> Dict:
    """Load a WiLoR output file (schema 1.0 or 2.0), optionally only the given frames.

    When ``frames`` is given, ``frame_idx`` is rebuilt to index into the loaded subset
    (frames not loaded get (-1, 0)).
    """
    with h5py.File(output_path, "r") as hf:
        meta = {k: hf.attrs[k] for k in hf.attrs}
        if meta.get("schema_version") != SCHEMA_VERSION:
            print(f"Schema version {meta.get('schema_version')} (current {SCHEMA_VERSION}); "
                  "see process.py for differences.")
        frame_idx = hf["frame_idx"][:]

        if frames is None:
            sel = slice(None)
        else:
            frames = [frames] if isinstance(frames, int) else list(frames)
            sel = np.concatenate([np.arange(s, s + c) for s, c in frame_idx[frames] if c > 0]
                                 + [np.zeros(0, dtype=np.int64)]).astype(np.int64)

        output = {k: hf[k][sel] for k in SCHEMA_DATA if k != "frame_idx"}
        output["mano"] = {k: hf["mano"][k][sel] for k in SCHEMA_MANO}

    if frames is not None:
        counts = np.bincount(output["img_idx"], minlength=len(frame_idx))
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        frame_idx = np.stack([np.where(counts > 0, starts, -1), counts], axis=1).astype(np.int32)
    output["frame_idx"] = frame_idx
    output["right"] = output["right"].astype(bool)
    output["meta"] = meta
    return output


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def visualize_output(output: Dict, video_or_dir_path: str, viz_dir: str, model_cfg,
                     mano_data_dir: str, device: torch.device):
    """Render all detected hands over the input frames and save them as JPEGs in ``viz_dir``."""
    os.makedirs(viz_dir, exist_ok=True)
    mano_cfg = {k.lower(): v for k, v in dict(model_cfg.MANO).items()}
    mano = MANO(**mano_cfg).to(device)
    renderer = Renderer(model_cfg, faces=mano.faces)
    meta = output["meta"]

    for frame_i, img in enumerate(tqdm(iter_frames(Path(video_or_dir_path).resolve()),
                                       total=len(output["frame_idx"]), desc="Rendering")):
        start, count = output["frame_idx"][frame_i]
        if count == 0:
            cv2.imwrite(os.path.join(viz_dir, f"{frame_i:06d}.jpg"), img)
            continue
        sel = np.arange(start, start + count)
        right = output["right"][sel]
        with torch.no_grad():
            verts = mano(**{k: torch.from_numpy(output["mano"][k][sel]).to(device)
                            for k in SCHEMA_MANO}, pose2rot=False).vertices.cpu().numpy()
        verts[~right, :, 0] *= -1
        img_h, img_w = img.shape[:2]
        cam_t, focal = full_image_cameras(output["cam"][sel], output["bboxes"][sel], meta, img_w, img_h)
        rgba = renderer.render_rgba_multiple(verts, cam_t=cam_t, render_res=[img_w, img_h],
                                             is_right=right, mesh_base_color=LIGHT_PURPLE,
                                             scene_bg_color=(1, 1, 1), focal_length=focal)
        base = img[:, :, ::-1].astype(np.float32) / 255.0
        overlay = base * (1 - rgba[:, :, 3:]) + rgba[:, :, :3] * rgba[:, :, 3:]
        cv2.imwrite(os.path.join(viz_dir, f"{frame_i:06d}.jpg"),
                    (255 * overlay[:, :, ::-1]).astype(np.uint8))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run WiLoR on a video and save hands to HDF5")
    parser.add_argument("--vid_or_img_dir", "-i", required=True, help="Input video or image directory")
    parser.add_argument("--output_path", "-o", required=True, help="Output .h5 file")
    parser.add_argument("--viz_dir", "-v", default=None, help="Save rendered overlays here")
    parser.add_argument("--viz_only", "-z", action="store_true",
                        help="Only visualise an existing output file (needs --viz_dir)")
    parser.add_argument("--checkpoint", default="./pretrained_models/wilor_final.ckpt")
    parser.add_argument("--cfg", default="./pretrained_models/model_config.yaml")
    parser.add_argument("--detector", default="./pretrained_models/detector.pt")
    parser.add_argument("--mano_data_dir", default="./mano_data/")
    parser.add_argument("--rescale_factor", type=float, default=2.0, help="Factor for padding the bbox")
    parser.add_argument("--det_conf", type=float, default=0.3, help="Hand detector confidence threshold")
    parser.add_argument("--img_batch_size", type=int, default=16, help="Frames per detection batch")
    parser.add_argument("--det_batch_size", type=int, default=32, help="Hands per WiLoR forward pass")
    parser.add_argument("--fast", action="store_true",
                        help="FP16 + ViT block dropping (faster, ~2-3 px different joints)")
    args = parser.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if args.viz_only:
        assert args.viz_dir, "--viz_only needs --viz_dir"
        model_cfg = load_wilor(args.checkpoint, args.cfg, config_only=True,
                               mano_data_dir=args.mano_data_dir)
        output = load_output(args.output_path)
    else:
        model, model_cfg, detector = load_models(args.checkpoint, args.cfg, args.detector,
                                                 args.mano_data_dir, device, fast=args.fast)
        output = process_single_video(args.vid_or_img_dir, model, model_cfg, detector, device,
                                      rescale_factor=args.rescale_factor, det_conf=args.det_conf,
                                      img_batch_size=args.img_batch_size,
                                      det_batch_size=args.det_batch_size, fast=args.fast)
        save_output(output, args.output_path)

    if args.viz_dir:
        visualize_output(output, args.vid_or_img_dir, args.viz_dir, model_cfg,
                         args.mano_data_dir, device)


if __name__ == "__main__":
    main()
