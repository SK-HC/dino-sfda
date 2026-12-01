# Copyright (c) Facebook, Inc. and its affiliates.
"""
FRD-SFOD : Foundation (DINOv2) Relation Distillation for Source-Free Detection.

This file is *self-contained* and additive: it implements the new modules
described in the design spec and plugs into ``student_sfda_RCNN`` without
touching the IRG baseline behaviour.

  Module A - DINOv2Teacher          : frozen DINOv2 (via timm), image -> F_D
  Module B - FRDModule._roi_feats   : teacher boxes -> RoIAlign on F_D -> z^D
  Module C - relation matrices      : R_D (DINOv2) and R_S (student, projected)
  Module D - FRDModule._relation_kl : relation distillation loss  L_rel
  Module E - FRDModule._contrastive : DINO-guided contrastive loss L_gcl + gating
  Module F - FRDModule._feature_map : offline cache load / live fallback

At inference time none of this is used (see student_sfda_rcnn.inference), so
there is zero DINOv2 / teacher overhead at test time.
"""
import os
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align, box_iou

logger = logging.getLogger(__name__)

# Large finite negative used to mask the relation-matrix diagonal before
# softmax. Using -inf would make ``P * log P`` produce NaNs on the diagonal.
_NEG = -1e4


# =====================================================================
# Module A - frozen DINOv2 teacher
# =====================================================================
class DINOv2Teacher(nn.Module):
    """Frozen DINOv2 ViT loaded through timm. Always eval(), never trained.

    forward(image) -> F_D of shape [1, C_D, Hp, Wp], where the spatial grid is
    H_in/14 x W_in/14 and H_in/W_in are the DINOv2 input size (forced to a
    multiple of the patch size 14).
    """

    def __init__(self, arch="vit_small_patch14_dinov2", weights="", layer=-1,
                 input_format="BGR"):
        super().__init__()
        import timm  # imported lazily so the IRG baseline never needs timm

        self.model = timm.create_model(
            arch,
            pretrained=(weights == ""),
            num_classes=0,
            dynamic_img_size=True,   # allow arbitrary (multiple-of-14) resolutions
        )
        if weights:
            state = torch.load(weights, map_location="cpu")
            state = state.get("model", state) if isinstance(state, dict) else state
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            logger.info("[DINOv2] loaded local weights %s (missing=%d unexpected=%d)",
                        weights, len(missing), len(unexpected))

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.patch = getattr(self.model, "patch_size", 14)
        if isinstance(self.patch, (tuple, list)):
            self.patch = self.patch[0]
        self.num_prefix = getattr(self.model, "num_prefix_tokens", 1)  # cls (+regs)
        self.embed_dim = self.model.embed_dim
        n_blocks = len(self.model.blocks)
        self.layer_idx = (n_blocks - 1) if layer == -1 else layer
        self.input_format = input_format

        cfg = getattr(self.model, "pretrained_cfg", None) or {}
        mean = cfg.get("mean", (0.485, 0.456, 0.406))
        std = cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("pix_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("pix_std", torch.tensor(std).view(1, 3, 1, 1))
        logger.info("[DINOv2] arch=%s C_D=%d patch=%d prefix=%d layer=%d",
                    arch, self.embed_dim, self.patch, self.num_prefix, self.layer_idx)

    @torch.no_grad()
    def _preprocess(self, image):
        """image: [3,H,W] (or [1,3,H,W]) in ``input_format``, value range [0,255]."""
        x = image.float()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if self.input_format == "BGR":
            x = x[:, [2, 1, 0], :, :]          # BGR -> RGB
        x = x / 255.0
        _, _, h, w = x.shape
        h14 = max(self.patch, int(round(h / self.patch)) * self.patch)
        w14 = max(self.patch, int(round(w / self.patch)) * self.patch)
        if (h14, w14) != (h, w):
            x = F.interpolate(x, size=(h14, w14), mode="bicubic", align_corners=False)
        x = (x - self.pix_mean) / self.pix_std
        return x

    @torch.no_grad()
    def forward(self, image):
        device = self.pix_mean.device
        x = self._preprocess(image).to(device)
        # reshape=True returns NCHW patch features with prefix tokens already removed
        feats = self.model.get_intermediate_layers(
            x, n=[self.layer_idx], reshape=True,
            return_prefix_tokens=False, norm=True,
        )
        return feats[0].float()                # [1, C_D, Hp, Wp]


# =====================================================================
# Modules B-F - relation construction + distillation losses
# =====================================================================
class FRDModule(nn.Module):
    """Owns the trainable student projection head and computes L_rel / L_gcl.

    If ``DINO.CACHE_DIR`` is set, DINOv2 is *not* instantiated here and feature
    maps are read from disk (env decoupling, Module F). Otherwise a frozen
    DINOv2 is held and run live.
    """

    def __init__(self, cfg, c_student=2048):
        super().__init__()
        d = cfg.DINO
        self.d = d
        self.cache_dir = d.CACHE_DIR
        self.use_cache = len(self.cache_dir) > 0
        self.roi_size = d.ROI_OUTPUT_SIZE
        self.patch = 14
        # scalar diagnostics from the most recent forward (read by the student
        # and pushed to EventStorage for the training-health plots).
        self.last_stats = {}

        # student projection head g(.) : C_S -> C_proj  (Module C, trainable)
        self.proj = nn.Sequential(
            nn.Linear(c_student, c_student),
            nn.ReLU(inplace=True),
            nn.Linear(c_student, d.C_PROJ),
        )

        if self.use_cache:
            self.dino = None
            logger.info("[FRD] using offline DINOv2 cache: %s", self.cache_dir)
        else:
            self.dino = DINOv2Teacher(d.ARCH, d.WEIGHTS, d.LAYER, cfg.INPUT.FORMAT)
            logger.info("[FRD] computing DINOv2 features live (no cache)")

    # ---------- Module F : fetch the DINOv2 feature map for an image ----------
    def _feature_map(self, weak_image, image_id, device):
        if self.use_cache:
            path = os.path.join(self.cache_dir, image_id + ".pt")
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"[FRD] cached DINOv2 feature not found: {path}\n"
                    f"Run tools/cache_dino_features.py over the WHOLE training set "
                    f"first, or set DINO.CACHE_DIR='' to compute features live.")
            obj = torch.load(path, map_location="cpu")
            f = obj["feat"] if isinstance(obj, dict) else obj
            if f.dim() == 3:
                f = f.unsqueeze(0)
            return f.float().to(device)
        return self.dino(weak_image.to(device))

    # ---------- Module B : teacher boxes -> RoIAlign on F_D -> z^D ----------
    def _roi_feats(self, f_d, boxes, det_h, det_w):
        """f_d: [1,C,Hp,Wp]; boxes: [N,4] xyxy in detector-input coords."""
        _, _, hp, wp = f_d.shape
        # map detector-input box coords -> DINOv2-input pixel coords (per axis,
        # so slight aspect-ratio rounding is absorbed). spatial_scale = 1/patch.
        sx = (wp * self.patch) / float(det_w)
        sy = (hp * self.patch) / float(det_h)
        b = boxes.clone().float()
        b[:, [0, 2]] *= sx
        b[:, [1, 3]] *= sy
        idx = torch.zeros(b.shape[0], 1, device=b.device, dtype=b.dtype)
        rois = torch.cat([idx, b], dim=1)                      # [N,5]
        z = roi_align(f_d, rois, output_size=(self.roi_size, self.roi_size),
                      spatial_scale=1.0 / self.patch, aligned=True)
        return F.adaptive_avg_pool2d(z, 1).flatten(1)          # [N, C_D]

    # ---------- Module D : relation distillation KL loss ----------
    def _relation_kl(self, r_d, r_s, tau):
        n = r_d.shape[0]
        eye = torch.eye(n, dtype=torch.bool, device=r_d.device)
        r_d = r_d.masked_fill(eye, _NEG)
        r_s = r_s.masked_fill(eye, _NEG)
        p_d = F.softmax(r_d / tau, dim=1)
        logp_d = F.log_softmax(r_d / tau, dim=1)
        logp_s = F.log_softmax(r_s / tau, dim=1)
        kl = p_d * (logp_d - logp_s)            # [N,N], teacher(DINOv2)->student
        kl = kl.masked_fill(eye, 0.0)           # drop diagonal self-similarity
        return kl.sum(dim=1).mean()             # (1/N) Σ_i KL(P_D[i] || P_S[i])

    # ---------- pseudo-class per proposal (for gating #2) ----------
    @staticmethod
    def _assign_pseudo_class(boxes, pseudo_results, iou_thr):
        n = boxes.shape[0]
        cls = torch.full((n,), -1, dtype=torch.long, device=boxes.device)
        if pseudo_results is None or len(pseudo_results) == 0:
            return cls
        pb = pseudo_results.gt_boxes.tensor.to(boxes.device)
        pc = pseudo_results.gt_classes.to(boxes.device)
        iou = box_iou(boxes, pb)                # [N,M]
        max_iou, arg = iou.max(dim=1)
        matched = max_iou > iou_thr
        cls[matched] = pc[arg[matched]]
        return cls

    # ---------- Module E : DINO-guided contrastive loss + 4 gatings ----------
    def _contrastive(self, z_s, r_d, objectness, pseudo_cls, iou):
        d = self.d
        n = z_s.shape[0]
        eye = torch.eye(n, dtype=torch.bool, device=z_s.device)

        # (4) uncertainty-ignore band: only confident pos/neg pairs are used
        pos = (r_d > d.EPS_POS) & (~eye)
        neg = (r_d < d.EPS_NEG) & (~eye)

        w = torch.ones(n, n, device=z_s.device)
        # (1) objectness gating : down-weight pairs touching low-objectness boxes
        if d.GATING.OBJECTNESS:
            o = torch.sigmoid(objectness.to(z_s.device))
            w = w * torch.min(o[:, None], o[None, :])
        # (2) pseudo-class gating : forbid cross-class positives (car vs truck)
        if d.GATING.PSEUDO_CLASS:
            has = pseudo_cls >= 0
            both = has[:, None] & has[None, :]
            diff = pseudo_cls[:, None] != pseudo_cls[None, :]
            pos = pos & (~(both & diff))
        # (3) spatial/IoU gating : up-weight same-instance (high-IoU) positives
        if d.GATING.SPATIAL_IOU:
            same_inst = (iou > d.SAME_INSTANCE_IOU).float()
            w = w * (1.0 + same_inst)

        sim = (z_s @ z_s.t()) / d.TAU_CON
        sim = sim - sim.max(dim=1, keepdim=True)[0].detach()   # numerical stability
        exp = torch.exp(sim)

        pos_w = pos.float() * w
        neg_m = neg.float()
        num = (exp * pos_w).sum(dim=1)
        den = num + (exp * neg_m).sum(dim=1)

        valid = (pos.sum(dim=1) > 0) & (num > 0) & (den > 0)
        if valid.sum() == 0:
            return z_s.sum() * 0.0
        loss = -torch.log(num[valid] / den[valid])
        return loss.mean()

    # ---------- top-level entry called by the student ----------
    def forward(self, weak_image, image_id, det_size, boxes, objectness,
                h_student, pseudo_results, device):
        d = self.d
        losses = {}
        z_s = F.normalize(self.proj(h_student), dim=1)          # [N, C_proj]
        n = z_s.shape[0]
        if n < 2:                                               # degenerate guard
            z = z_s.sum() * 0.0
            if d.USE_REL:
                losses["loss_rel"] = z
            if d.USE_GCL:
                losses["loss_gcl"] = z
            return losses

        det_h, det_w = int(det_size[0]), int(det_size[1])
        f_d = self._feature_map(weak_image, image_id, device)
        z_d = F.normalize(self._roi_feats(f_d, boxes, det_h, det_w), dim=1)  # [N,C_D]
        r_d = z_d @ z_d.t()                                     # [N,N] cosine, no grad
        r_s = z_s @ z_s.t()                                     # [N,N] cosine, grad

        if d.USE_REL:
            losses["loss_rel"] = d.LAMBDA_REL * self._relation_kl(r_d, r_s, d.TAU_REL)
        if d.USE_GCL:
            iou = box_iou(boxes, boxes)
            pcls = self._assign_pseudo_class(boxes, pseudo_results, d.PSEUDO_IOU_THR)
            losses["loss_gcl"] = d.LAMBDA_GCL * self._contrastive(
                z_s, r_d, objectness, pcls, iou)
        return losses


def build_frd_module(cfg, c_student=2048):
    """Returns an FRDModule if DINO.ENABLED else None."""
    if not cfg.DINO.ENABLED:
        return None
    return FRDModule(cfg, c_student=c_student)
