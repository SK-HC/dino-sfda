# FRD-SFOD：在 IRG 上构建「冻结 DINOv2 关系蒸馏」的 Source-Free 目标检测

本文件记录在 IRG (CVPR 2023) 基线之上新增的 **Foundation Relation Distillation (FRD-SFOD)**
模块，以及如何按阶段运行。核心思想：用**冻结的 DINOv2** 提供跨域鲁棒的**关系先验**，以
**relation-level 蒸馏**（`L_rel`）+ **DINO 引导对比**（`L_gcl` + 4 个 gating）注入 student
detector。**全程 source-free，推理期零额外开销**（DINOv2/Teacher 在 `inference()` 中完全不参与）。

---

## 1. 新增 / 改动的文件

| 文件 | 作用 |
|---|---|
| `detectron2/modeling/meta_arch/dino_relation.py` | **新增**。Module A–F：`DINOv2Teacher`（冻结 DINOv2）、`FRDModule`（投影头 + `L_rel` + `L_gcl` + 4 gating + 缓存读取）。 |
| `detectron2/modeling/meta_arch/student_sfda_rcnn.py` | **挂钩**。`from_config` 里 `build_frd_module(cfg)`；`forward` 末尾用**同一套 teacher proposal boxes** 计算并 `losses.update(frd_losses)`。IRG 原有逻辑一行未改。 |
| `detectron2/config/defaults.py` | **新增** `_C.DINO` 配置组（见第 4 节）。`DINO.ENABLED=False` 时完全等价于原版 IRG。 |
| `configs/sfda/sfda_foggy_frd.yaml` | **新增**。C→Foggy 的 FRD 配置，默认 = **阶段 3（只有 `L_rel`）**。 |
| `tools/cache_dino_features.py` | **新增**。Module F：离线把每张目标域图的 DINOv2 特征 `F_D` 存盘。 |
| `tools/visualize_dino_alignment.py` | **新增**。Module B 坐标对齐**可视化验证**（必做）。 |

设计要点：
- **加法式、可配置**：新损失只是在 IRG 之上 `losses.update(...)`。`USE_REL/USE_GCL` 控制开关，
  方便消融（关掉即回到 IRG 基线）。
- **几何天然对齐**：`SW_DatasetMapper` 里 `image_strong` 是在 `image_weak` 上只做**光度增强**，二者
  几何完全一致；teacher 的 RPN proposal 同时供 student RoI 和 DINOv2 RoIAlign 使用，无需任何逆变换。
- **缓存 = 环境解耦**：设 `DINO.CACHE_DIR` 后，**训练时根本不实例化 DINOv2**（`import timm` 是惰性的），
  训练栈与 DINOv2 栈解耦。

---

## 2. 环境

- 训练 / 缓存可在同一个 conda 环境 `irg_sfda`（python 3.8, torch 2.4.1, detectron2）完成。
- DINOv2 通过 **timm** 加载（已在 `irg_sfda` 安装 `timm`）。**禁止 ViT-G**；调试用 ViT-S，主结果用 ViT-B。
- 本机无 CUDA：命令行末尾追加 `MODEL.DEVICE cpu`（或 `mps`）即可。

```bash
conda activate irg_sfda
# 若未装：pip install timm
```

---

## 3. 按阶段运行（对应改造说明书 §7）

### 阶段 0 —— 跑通 IRG 基线（不涉及新代码）
```bash
python tools/train_st_sfda_net.py \
  --config-file configs/sfda/sfda_foggy.yaml \
  --model-dir ./source_model/cityscape_baseline/model_final.pth \
  MODEL.DEVICE cpu
```
记录 C→Foggy 的 mAP 作为对照。

### 阶段 1+2 —— DINOv2 缓存 + 坐标对齐验证（★最关键）
```bash
# (1) 离线缓存全部目标域图的 F_D（ViT-S 调试）
python tools/cache_dino_features.py \
  --config-file configs/sfda/sfda_foggy_frd.yaml \
  --dataset cityscape_2007_train_t \
  --output ./dino_cache/foggy_vits \
  --arch vit_small_patch14_dinov2 --device cpu
# 提示：CPU 约 1.3 img/s（~38min/2974 张），每张 ~2.7MB(fp16)，整套 ~8.5GB

# (2) 可视化验证框是否对准目标（必做，否则静默失败）
python tools/visualize_dino_alignment.py \
  --config-file configs/sfda/sfda_foggy_frd.yaml \
  --model-dir ./source_model/cityscape_baseline/model_final.pth \
  --output ./dino_vis --num 6 --device cpu
```
打开 `./dino_vis/*_align.jpg`：左图绿框应落在车/人等目标上；右图特征热力图上目标应"发亮"。
终端打印的 `z_norm` 应为有限、非全零。**通过这一关后再继续。**

### 阶段 3 —— 最小可行版（只有 `L_rel`）
`configs/sfda/sfda_foggy_frd.yaml` 默认即此配置（`USE_REL=True, USE_GCL=False`）。
```bash
python tools/train_st_sfda_net.py \
  --config-file configs/sfda/sfda_foggy_frd.yaml \
  --model-dir ./source_model/cityscape_baseline/model_final.pth \
  MODEL.DEVICE cpu
```
目标：训练初期 `loss_rel` 明显下降；**mAP ≥ IRG 基线**（持平即说明没破坏，idea 可继续）。

### 阶段 4 —— 完整方法（加 `L_gcl` + 4 gating）
打开对比损失（命令行覆盖，或改 yaml）：
```bash
python tools/train_st_sfda_net.py \
  --config-file configs/sfda/sfda_foggy_frd.yaml \
  --model-dir ./source_model/cityscape_baseline/model_final.pth \
  MODEL.DEVICE cpu DINO.USE_GCL True
```

### 阶段 5 —— 消融与主结果
- 关 `L_rel`：`DINO.USE_REL False`；关某个 gating：`DINO.GATING.PSEUDO_CLASS False` 等。
- 换 ViT-B 主结果：先重跑缓存 `--arch vit_base_patch14_dinov2 --output ./dino_cache/foggy_vitb`，
  再训练时 `DINO.ARCH vit_base_patch14_dinov2 DINO.CACHE_DIR ./dino_cache/foggy_vitb`。
- `dino_layer` 消融：缓存与训练同时设 `DINO.LAYER`（-1=最后一层）。

---

## 4. 配置项（`_C.DINO`，默认值见 `defaults.py` 与 yaml）

| 配置 | 默认 | 说明 |
|---|---|---|
| `DINO.ENABLED` | False(yaml里True) | 总开关，False=纯 IRG |
| `DINO.ARCH` | `vit_small_patch14_dinov2` | 调试 S；主结果 `vit_base_patch14_dinov2` |
| `DINO.WEIGHTS` | "" | 本地 timm 权重；空=timm 自动下载 |
| `DINO.LAYER` | -1 | 取哪个 block 的 patch 特征（消融项） |
| `DINO.CACHE_DIR` | "" | 设了就读缓存且**不实例化 DINOv2**；空=实时算 |
| `DINO.ROI_OUTPUT_SIZE` | 7 | DINOv2 特征上的 RoIAlign 输出尺寸 |
| `DINO.C_PROJ` | 256 | student 投影头输出维 |
| `DINO.USE_REL` / `LAMBDA_REL` / `TAU_REL` | True/1.0/0.2 | `L_rel`（KL 关系蒸馏） |
| `DINO.USE_GCL` / `LAMBDA_GCL` / `TAU_CON` | True/0.5/0.1 | `L_gcl`（对比） |
| `DINO.EPS_POS` / `EPS_NEG` | 0.7 / 0.3 | 正/负对阈值；中间带忽略(gating ④) |
| `DINO.GATING.OBJECTNESS` | True | gating ① objectness 加权 |
| `DINO.GATING.PSEUDO_CLASS` | True | gating ② 禁止跨类正对 |
| `DINO.GATING.SPATIAL_IOU` | True | gating ③ 同实例(高IoU)加权 |

总损失：`L_total = L_det(IRG) + Σ IRG图损失 + λ₁·L_rel + λ₂·L_gcl`。

---

## 5. 实现要点与陷阱（已落实）

- **KL 方向**：`F.kl_div` 以 DINOv2 分布为 target（teacher→student）；对角线自相似在 softmax 前用
  大负数屏蔽并在求和时置零，避免 `0·log0` 产生 NaN。
- **坐标映射**：box 从检测器输入坐标系按 `sx=Wp·14/W_det, sy=Hp·14/H_det` 缩放到 DINOv2 输入坐标系，
  `roi_align(..., spatial_scale=1/14, aligned=True)`，逐轴缩放吸收 14 取整误差。
- **缓存几何一致性**：FRD 配置已设 `INPUT.RANDOM_FLIP="none"`，保证缓存与训练几何确定一致。
- **DINOv2 只吃弱增强**：缓存/前向用 `image_weak`/resize-only，绝不喂强增强。
- **prefix token**：用 `model.num_prefix_tokens` 通用丢弃 cls(+register) token。
- **缓存缺失**：训练时若某图无缓存会**明确报错**并提示先跑缓存脚本（而非静默）。

---

## 6. 已通过的自检

- `DINO.ENABLED=False` → `build_frd_module` 返回 `None`，模型 == 原 IRG。
- 合成数据：`L_rel`/`L_gcl` 数值正常、可反传、N<2 退化保护返回 0。
- 真实端到端：源模型 + 真实 batch + teacher(300 proposals/十余 pseudo-dets) → student 同时输出
  `loss_rel≈0.57 / loss_gcl≈1.23`（与 IRG 各损失同数量级），梯度回流到投影头。
- Module A：timm 预训练 DINOv2-S 前向 `F_D=(1,384,43,86)`、有限值。
- Module F：缓存脚本产出 fp16 `(384,43,86)` 的 `.pt`，可正确读回，`image_id` 与训练侧一致。
