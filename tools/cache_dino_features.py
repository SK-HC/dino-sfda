#!/usr/bin/env python
# Copyright (c) Facebook, Inc. and its affiliates.
"""
FRD-SFOD Module F : offline DINOv2 feature cache.

Runs the frozen DINOv2 once over every target-domain image (under the SAME
deterministic *weak* geometry the detector sees: ResizeShortestEdge only, no
flip) and stores the patch feature map F_D = [C_D, Hp, Wp] to disk, keyed by
image_id. Training then reads these back instead of running DINOv2 every step.

This lets DINOv2 (new torch stack) be run in a separate environment from the
IRG training stack (old torch stack) -- see the spec's "environment decoupling".

Usage:
    python tools/cache_dino_features.py \
        --config-file configs/sfda/sfda_foggy_frd.yaml \
        --dataset cityscape_2007_train_t \
        --output ./dino_cache/foggy_vits \
        --arch vit_small_patch14_dinov2
"""
import argparse
import os

import torch
from tqdm import tqdm

from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.modeling.meta_arch.dino_relation import DINOv2Teacher


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config-file", required=True)
    p.add_argument("--dataset", default="cityscape_2007_train_t",
                   help="registered target-domain dataset name")
    p.add_argument("--output", required=True, help="cache output dir")
    p.add_argument("--arch", default=None,
                   help="override DINO.ARCH (e.g. vit_base_patch14_dinov2)")
    p.add_argument("--weights", default=None, help="override DINO.WEIGHTS")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--fp16", action="store_true", default=True,
                   help="store features as float16 (default on)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="debug: cache only N images")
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
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)

    arch = args.arch or cfg.DINO.ARCH
    weights = args.weights if args.weights is not None else cfg.DINO.WEIGHTS
    layer = cfg.DINO.LAYER
    device = pick_device(args.device)
    os.makedirs(args.output, exist_ok=True)
    print(f"[cache] dataset={args.dataset} arch={arch} layer={layer} device={device}")

    dino = DINOv2Teacher(arch, weights, layer, input_format=cfg.INPUT.FORMAT).to(device)
    dino.eval()

    # deterministic weak geometry: short-edge resize only (matches training when
    # INPUT.RANDOM_FLIP == "none"); no photometric / geometric randomness.
    aug = T.ResizeShortestEdge(
        cfg.INPUT.MIN_SIZE_TRAIN, cfg.INPUT.MAX_SIZE_TRAIN, "choice")

    dicts = DatasetCatalog.get(args.dataset)
    if args.limit > 0:
        dicts = dicts[: args.limit]
    print(f"[cache] {len(dicts)} images -> {args.output}")

    for d in tqdm(dicts):
        image_id = os.path.splitext(os.path.basename(d["file_name"]))[0]
        out_path = os.path.join(args.output, image_id + ".pt")
        if os.path.exists(out_path) and not args.overwrite:
            continue
        img = utils.read_image(d["file_name"], format=cfg.INPUT.FORMAT)
        inp = T.AugInput(img)
        aug(inp)
        tensor = torch.as_tensor(inp.image.transpose(2, 0, 1).copy())  # [3,H,W]
        with torch.no_grad():
            f_d = dino(tensor)[0].cpu()                                 # [C_D,Hp,Wp]
        if args.fp16:
            f_d = f_d.half()
        torch.save({"feat": f_d, "det_size": tuple(inp.image.shape[:2])}, out_path)

    print(f"[cache] done -> {args.output}")


if __name__ == "__main__":
    main()
