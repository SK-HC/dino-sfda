#!/usr/bin/env python
# Copyright (c) Facebook, Inc. and its affiliates.
"""
FRD-SFOD Module B verification (MANDATORY before trusting L_rel / L_gcl).

For a few target images this script:
  1. builds the teacher detector and gets its RPN proposals (weak image),
  2. runs frozen DINOv2 -> F_D,
  3. scales the proposal boxes into the DINOv2 input frame and draws them on
     top of the DINOv2 input image,
  4. overlays the per-patch feature magnitude of F_D (objects should light up),
  5. prints z_i^D norm stats (must be non-zero / finite).

If the boxes do not visibly sit on objects, coordinate alignment is broken and
L_rel will "train" (loss goes down) while learning nothing -- the silent
failure the spec warns about.

Usage:
    python tools/visualize_dino_alignment.py \
        --config-file configs/sfda/sfda_foggy_frd.yaml \
        --model-dir ./source_model/cityscape_baseline/model_final.pth \
        --output ./dino_vis --num 6
"""
import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from detectron2.config import get_cfg
from detectron2.data import build_detection_train_loader
from detectron2.data.detection_utils import convert_image_to_rgb
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.modeling.meta_arch.dino_relation import DINOv2Teacher


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config-file", required=True)
    p.add_argument("--model-dir", required=True, help="source detector checkpoint")
    p.add_argument("--output", default="./dino_vis")
    p.add_argument("--num", type=int, default=6)
    p.add_argument("--topk", type=int, default=40, help="boxes drawn per image")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def pick_device(choice):
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    args = parse_args()
    device = pick_device(args.device)
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.defrost()
    cfg.SOURCE_FREE.TYPE = True
    cfg.MODEL.META_ARCHITECTURE = "teacher_sfda_RCNN"
    cfg.MODEL.DEVICE = str(device)
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.freeze()
    os.makedirs(args.output, exist_ok=True)

    model = build_model(cfg)
    DetectionCheckpointer(model).load(args.model_dir)
    model.eval().to(device)

    dino = DINOv2Teacher(cfg.DINO.ARCH, cfg.DINO.WEIGHTS, cfg.DINO.LAYER,
                         input_format=cfg.INPUT.FORMAT).to(device).eval()
    patch = dino.patch

    loader = build_detection_train_loader(cfg)
    done = 0
    for data in loader:
        if done >= args.num:
            break
        with torch.no_grad():
            _, _, proposals, _ = model(data, mode="train")
        boxes = proposals[0].proposal_boxes.tensor[: args.topk].to(device)

        weak = data[0]["image_weak"]                       # [3,H,W] in INPUT.FORMAT
        det_h, det_w = weak.shape[1], weak.shape[2]
        with torch.no_grad():
            f_d = dino(weak)                               # [1,C,Hp,Wp]
        _, c, hp, wp = f_d.shape

        # ---- draw boxes on the DINOv2 input image ----
        rgb = convert_image_to_rgb(weak.permute(1, 2, 0), cfg.INPUT.FORMAT)
        canvas = cv2.resize(np.ascontiguousarray(rgb[:, :, ::-1]),
                            (wp * patch, hp * patch))       # BGR for cv2
        sx = (wp * patch) / float(det_w)
        sy = (hp * patch) / float(det_h)
        for b in boxes.cpu().numpy():
            x1, y1, x2, y2 = b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)),
                          (0, 255, 0), 2)

        # ---- feature-magnitude heatmap (objects should light up) ----
        mag = f_d[0].norm(dim=0)                            # [Hp,Wp]
        mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-6)
        heat = (mag.cpu().numpy() * 255).astype(np.uint8)
        heat = cv2.applyColorMap(cv2.resize(heat, (wp * patch, hp * patch)),
                                 cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(canvas, 0.6, heat, 0.4, 0)

        out = np.concatenate([canvas, overlay], axis=1)
        name = os.path.splitext(os.path.basename(data[0]["file_name"]))[0]
        cv2.imwrite(os.path.join(args.output, f"{name}_align.jpg"), out)

        # ---- z_i^D norm sanity ----
        from torchvision.ops import roi_align
        b = boxes.clone().float()
        b[:, [0, 2]] *= sx
        b[:, [1, 3]] *= sy
        idx = torch.zeros(b.shape[0], 1, device=device)
        z = roi_align(f_d, torch.cat([idx, b], 1), output_size=(7, 7),
                      spatial_scale=1.0 / patch, aligned=True)
        z = F.adaptive_avg_pool2d(z, 1).flatten(1)
        norms = z.norm(dim=1)
        print(f"[{name}] grid={hp}x{wp} C_D={c} boxes={len(boxes)} "
              f"z_norm[min/mean/max]={norms.min():.3f}/{norms.mean():.3f}/"
              f"{norms.max():.3f} finite={torch.isfinite(z).all().item()}")
        done += 1

    print(f"[vis] wrote {done} images to {args.output}")


if __name__ == "__main__":
    main()
