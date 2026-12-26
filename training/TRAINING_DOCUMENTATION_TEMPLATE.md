# vision-drive — Object Detection Model Training & Evaluation Report

> **How to use this template:** Run `training/YOLOv8n_Transfer_Learning_Colab.ipynb` on Google Colab, download `hybrid_robot_training_bundle.zip`, and fill in the bracketed `[...]` fields + figures below using the auto-generated `docs/training_report_summary.md` and plots inside the bundle.

---

## 1. Role of the Object Detection Model in the Hybrid Architecture

Our autonomous obstacle-avoidance robot (AI-Thinker ESP32-CAM + DRV8833 4-motor chassis) uses a **two-model Hybrid Computer Vision pipeline** hosted on a laptop server (`vision_server/`):

```text
ESP32-CAM MJPEG Stream (320x240)
   ├──> Model 1: Depth Anything V2 Small (Pretrained, Zero-Shot)
   │       -> Dense relative closeness map (3-Zone Left / Center / Right controller)
   │       -> Avoids ANY physical obstacle regardless of class (walls, table legs, boxes)
   │
   └──> Model 2: Transfer-Learned YOLOv8n (Custom Trained in Google Colab -> best.pt)
           -> Detects target obstacle classes with bounding boxes, labels, and confidence
           -> Fuses each bounding box with the depth map (75th-percentile closeness inside box)
           -> Triggers caution slowdown when high-priority classes (e.g. person/pet) are nearby
```

**Why both models?**
- A bounding-box detector alone can only avoid classes present in its training dataset and does not directly measure distance to arbitrary surfaces (like blank walls).
- Depth Anything V2 handles class-agnostic geometry/distance, while our **transfer-learned YOLOv8n** provides semantic object recognition (bounding boxes + class labels) tailored to our robot's low-angle ESP32-CAM viewpoint.

---

## 2. Dataset Collection & Annotation

### 2.1 Data Acquisition
- **Capture Device:** AI-Thinker ESP32-CAM (`OV2640`) mounted at robot chassis height (~`[X]` cm above floor) [+ optional supplementary images from `[Roboflow Universe / webcam / phone]`]
- **Capture Tool:** `training/capture_dataset.py` (logs saved in `capture_session_log.json`)
- **Capture Resolution:** `[e.g. 320x240 QVGA or 640x480 VGA]`
- **Environments & Lighting Conditions:** `[e.g. indoor hallway, classroom floor, bright daylight, warm artificial light, varying angles & partial occlusions]`

### 2.2 Target Classes & Annotation Tool
- **Annotation Tool:** `[Roboflow / CVAT / LabelImg]`
- **Export Format:** YOLOv8 (`class_id x_center y_center width height`, normalized `[0, 1]`)
- **Target Classes (`N = [...]`):** `[e.g. person, chair, bottle, box, cone, backpack]`

### 2.3 Dataset Split & Class Distribution
*(Copy counts from `training_report_summary.md` / `dataset_class_distribution.png`)*

| Split | Images | Background (Empty) Images | Total Bounding Boxes | Share (%) |
| :--- | ---: | ---: | ---: | ---: |
| **Train** | `[...]` | `[...]` | `[...]` | `[~70-80%]` |
| **Validation** | `[...]` | `[...]` | `[...]` | `[~15-20%]` |
| **Test** *(optional)* | `[...]` | `[...]` | `[...]` | `[~0-10%]` |
| **Total** | `[...]` | `[...]` | `[...]` | **100%** |

- **Figure 1:** Insert `docs/dataset_class_distribution.png` (Class Distribution by Split).
- **Figure 2:** Insert `docs/sample_ground_truth_grid.png` (Annotated Ground-Truth Bounding Boxes).
- **Class Imbalance Notes:** `[Note any underrepresented classes and how you addressed them, e.g., capturing more frames or data augmentation.]`

---

## 3. Transfer Learning Setup & Methodology

### 3.1 Model Selection & Pretrained Initialization
- **Architecture:** **YOLOv8n** (Nano variant, ~3.2M parameters, anchor-free decoupled detection head, CSPDarknet backbone + PANet neck).
- **Why Transfer Learning?** Training a detector from random initialization requires tens of thousands of labeled images. Initializing from COCO-pretrained `yolov8n.pt` reuses general visual features (edges, textures, shapes) and converges quickly on a custom robot dataset.
- **Layer Freezing Strategy:** `[e.g. freeze=10 (CSPDarknet backbone frozen for small dataset) OR freeze=0 (full end-to-end fine-tuning)]`.

### 3.2 Training Environment (Google Colab)
*(Copy from `training_report_summary.md`)*
- **GPU:** `[e.g. NVIDIA Tesla T4 (15.0 GB VRAM)]`
- **Frameworks:** `PyTorch [...]`, `Ultralytics [...]`, `CUDA [...]`
- **Total Training Time:** `[...]` minutes (`[...]` seconds)

### 3.3 Hyperparameters & Data Augmentations

| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| Base Weights | `yolov8n.pt` | Lightweight COCO-pretrained backbone for real-time laptop inference |
| Image Size (`imgsz`) | `[640 or 320]` | `[640 for small-object detail during training; 320 for ESP32-CAM speed]` |
| Epochs | `[50]` | Sufficient for transfer learning convergence with early stopping |
| Batch Size | `[16]` | Fits comfortably in Colab T4 VRAM with stable BatchNorm statistics |
| Backbone Freeze (`freeze`) | `[10 or 0]` | `[Prevents overfitting on <500 images / full adaptation on 500+ images]` |
| Early Stopping (`patience`) | `[15]` | Stops automatically if validation mAP plateaus |
| Initial LR (`lr0`) / Optimizer | `[0.01 / auto]` | Standard Ultralytics transfer learning schedule |
| Horizontal Flip (`fliplr`) | `0.5` | Left/right symmetry is valid for obstacle navigation |
| Vertical Flip (`flipud`) | `0.0` | Disabled because the ESP32-CAM is mounted upright |
| Color/Lighting (`hsv_h/s/v`) | `0.015 / 0.6 / 0.4` | Improves robustness to ESP32-CAM auto-exposure & indoor lighting changes |
| Mosaic (`mosaic`) | `1.0` | Improves small-object and multi-obstacle generalization |

---

## 4. Training Progression & Convergence Analysis

- **Figure 3:** Insert `train_plots/results.png` (Training & Validation `box_loss`, `cls_loss`, `dfl_loss`, `Precision`, `Recall`, `mAP@0.5`, `mAP@0.5:0.95`).

**Observations:**
- **Convergence:** `[Describe the epoch where losses stabilized and peak validation mAP was achieved.]`
- **Overfitting Check:** `[Compare train vs val loss curves; note whether early stopping triggered or if val loss began rising.]`
- **Iterations / Experiments (if multiple runs were done):**

| Run # | Change Made (Dataset / Hyperparams) | Val mAP@0.5 | Val mAP@0.5:0.95 | Takeaway |
| :--- | :--- | ---: | ---: | :--- |
| Run 1 | `[Baseline: e.g. freeze=10, 30 epochs]` | `[...]` | `[...]` | `[...]` |
| Run 2 | `[e.g. added 150 low-angle ESP32 frames, freeze=0]` | `[...]` | `[...]` | `[...]` |

---

## 5. Quantitative & Qualitative Evaluation

### 5.1 Validation Metrics Table
*(Paste the auto-generated Markdown table from `docs/training_report_summary.md`)*

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | ---: | ---: | ---: | ---: |
| **All (Mean)** | `[...]` | `[...]` | `[...]` | `[...]` |
| `[class_1]` | `[...]` | `[...]` | `[...]` | `[...]` |
| `[class_2]` | `[...]` | `[...]` | `[...]` | `[...]` |

### 5.2 Diagnostic Curves & Confusion Matrix
- **Figure 4:** Insert `val_plots/confusion_matrix_normalized.png` (or `confusion_matrix.png`).
- **Figure 5:** Insert `val_plots/BoxPR_curve.png` (Precision-Recall Curve) and `val_plots/BoxF1_curve.png` (F1-Confidence Curve — note the optimal confidence threshold used in `vision_server/`).

### 5.3 Qualitative Predictions & Error Analysis
- **Figure 6:** Insert `docs/val_predictions_grid.png` (Predicted Bounding Boxes + Confidence Scores).
- **Strengths:** `[Which classes detected reliably and at what distances/angles?]`
- **Failure Cases & Limitations:** `[Discuss missed detections, false positives, motion blur from ESP32-CAM, low-light noise, or similar-looking classes confused in the confusion matrix.]`

---

## 6. Deployment & Hybrid Integration Verification

### 6.1 Integrating `best.pt` Into `vision_server/`
1. Copied `best.pt` to `vision_server/weights/best.pt`.
2. Launched the Hybrid Vision Server:
   ```powershell
   python server.py --source http://192.168.4.1:81/stream --esp-ip 192.168.4.1 --yolo-weights weights/best.pt --yolo-conf 0.40 --yolo-imgsz 320
   ```
3. Verified via `GET /status` that `yolo_model` reports `best.pt` and `yolo_classes` matches our custom trained classes.

### 6.2 Runtime Performance Benchmark

| Environment | Resolution (`imgsz`) | Mean YOLO Latency (ms) | Full Hybrid Pipeline FPS (Depth + YOLO) |
| :--- | :---: | ---: | ---: |
| Google Colab (`[T4 GPU]`) | `320` | `[...]` ms | N/A (YOLO only) |
| Google Colab (`[T4 GPU]`) | `640` | `[...]` ms | N/A (YOLO only) |
| Deployment Laptop (`[GPU/CPU name]`) | `320` | `[...]` ms | `[...]` FPS |

- **Figure 7:** Insert screenshot of the live Web Dashboard (`http://localhost:8000`) showing split-screen **RGB + Custom Bounding Boxes (with fused `d:` closeness)** alongside the **Depth Anything V2 Heatmap & 3-Zone Steering Decision**.

---

## 7. Conclusion & Future Improvements
- `[Summarize final mAP, real-time robot FPS, and how well custom bounding boxes + depth-based avoidance worked together.]`
- `[List concrete next steps: e.g., collecting more hard-negative frames in dim hallways, exporting to ONNX/TensorRT for higher FPS, or expanding caution classes.]`
