# Developer Handover Guide — Explainable Ad Virality & Brand Safety Studio (v2.0 Neural)

This document explains the end-to-end architecture, transformer model sourcing, scoring formulas, and exact UI metric calculations for the **Neural Edition (`v2.0-neural`)** so a new developer can understand, maintain, and extend the codebase from scratch.

---

## 1. Repository Layout & Version Distinction

There are two sibling directories in the workspace:

- **`explainable-ad-studio/` (`ENGINE_VERSION = "1.1-heuristic"`)**
  - Reference heuristic-only baseline (`app.py`). Contains no PyTorch/ViT or Hugging Face transformer models; AI-dependent checks report `"NOT RUN"`.
- **`explainable-ad-studio-neural/` (`ENGINE_VERSION = "2.0-neural"`)**
  - The active **Neural Edition** (`app.py`, `NEURAL_ARCHITECTURE.md`) that powers the **Neural Prediction & Audit Summary** dashboard.

All file references in this guide point to `explainable-ad-studio-neural/app.py`.

---

## 2. Tech Stack & Runtime Dependencies

- **UI Framework:** `gradio` (`gr.Blocks`)
- **Deep Learning / Transformers:** `torch`, `torchvision`, `timm`, `transformers`
- **Computer Vision & Signal Processing:** `opencv-python` (`cv2`), `numpy`, `Pillow` (`PIL`), `matplotlib`
- **Social Media URL Ingestion (Optional):** `yt-dlp` (plus `ffmpeg` on `PATH` for muxing best video+audio MP4 streams)

### Device Selection
- Configured at startup (`app.py` line 65):
  - `DEVICE = "cuda"` if `torch` is installed and `torch.cuda.is_available()` is `True`, otherwise `"cpu"`.
- All neural imports (`torch`, `transformers`, `timm`) are wrapped in `try/except` blocks (`TORCH_AVAILABLE`, `TRANSFORMERS_AVAILABLE`, `TIMM_AVAILABLE`), allowing graceful degradation to OpenCV/rule-based fallbacks if a dependency or weight download fails.

---

## 3. Where the Transformers Are Picked From

The application uses **two pretrained transformers**, instantiated once at module load (`vision_backbone` and `safety_auditor` at lines 298–299):

### A. Vision Transformer (ViT) — `NeuralVisionBackbone` (lines 132–236)
- **Source:** Loaded via **`timm`** (`timm.create_model("vit_tiny_patch16_224", pretrained=True)`).
  - On first run, `timm` downloads the ImageNet-pretrained `vit_tiny_patch16_224` weights (~5.7M parameters) from Hugging Face Hub / `timm` cache and caches them locally.
  - Set to `.eval()` mode and moved to `DEVICE`.
- **Input Preprocessing:** `224 × 224` RGB resize, `ToTensor()`, normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
- **Two Uses in `app.py`:**
  1. **ViT Attention / Saliency Heatmap (`extract_vit_attention_map`, lines 165–198):**
     - Calls `self.vit_model.forward_features(img_tensor)` to obtain `[1, 197, C]` token embeddings (1 `[CLS]` token + 196 spatial `16×16` patch tokens).
     - Computes **cosine similarity** between the `[CLS]` token (`feat[:, 0, :]`) and each patch token (`feat[:, 1:, :]`), reshapes the 196 scores into a `14 × 14` grid, min-max normalizes to `[0, 1]`, upsamples via bicubic interpolation to `512 × 512`, applies `cv2.COLORMAP_VIRIDIS`, and alpha-blends (40% heatmap / 60% original frame) onto the peak hook frame.
     - *(Fallback if `timm`/ViT is unavailable: Sobel edge magnitude + Gaussian center prior with `COLORMAP_JET`.)*
  2. **Neural Composition & Saliency Score (`compute_neural_aesthetics`, lines 200–236):**
     - Extracts the `[CLS]` vector `feats[:, 0, :]`, computes its L2 norm `energy = np.linalg.norm(cls_vec)`, and maps it via `clip(40.0 + (energy % 45.0), 35.0, 96.0)` (falls back to `65.0` if ViT is not loaded).

### B. NLP Zero-Shot Transformer — `NeuralSafetyAuditor` (lines 239–295)
- **Source:** Loaded via **Hugging Face `transformers`**:
  ```python
  pipeline(
      "zero-shot-classification",
      model="typeform/distilbert-base-uncased-mnli",
      device=0 if device == "cuda" else -1,
  )
  ```
  - Downloads/caches `typeform/distilbert-base-uncased-mnli` (~66M parameters, DistilBERT fine-tuned on MNLI).
- **When It Runs (`audit_policy_claims`, lines 261–295):**
  - Skipped if no copy (`headline`, `ad_copy`, `cta_text`) is supplied (`N/A`).
  - First checks hardcoded whole-word regexes in `POLICY_RISK_PHRASES` (immediate `FAIL` if matched).
  - Otherwise runs zero-shot classification against 3 candidate labels:
    1. `"exaggerated guarantee or get-rich-quick claim"`
    2. `"safe advertising product promotion"`
    3. `"misleading medical cure or weight loss"`
  - Flags `REVIEW` if either risk label is the top prediction with confidence `> 0.65`; otherwise returns `PASS`.

---

## 4. End-to-End Execution Pipeline

1. **Media Ingestion (`load_media` / `fetch_media_from_url`, lines 339–545)**
   - **Image (`load_image`):** Opens image, applies EXIF orientation, converts to RGB, thumbnails to max `1024 × 1024`, wraps in `MediaBundle`.
   - **Video (`load_video`):** Single-pass sequential `cv2.VideoCapture` decode (capped at `MAX_VIDEO_SECONDS = 180`s; invalid FPS defaults to `30.0`):
     - Computes per-frame WCAG relative luminance on `32 × 18` RGB downsamples (`luminance` array).
     - Samples `timeline` thumbnails (`THUMB_LONG_SIDE = 384`) at **`~4 fps`** during the first `3.0s` (`HOOK_SECONDS`) and **`~1 fps`** afterwards.
     - Stores `64 × 64` grayscale frames for:
       - `hook_gray`: `t < 3.0s`
       - `thumb_gray`: `t < 1.5s`
       - `first_frames_gray`: `t < 0.5s`
       - `last_frames_gray`: sliding buffer of the last 10 frames of the video.
     - Extracts up to 8 evenly spaced `keyframes` from `timeline`.
   - **URL (`fetch_media_from_url`):** Uses `yt_dlp` to download the creative to a temp directory and extracts public metadata (views, likes, comments, duration, interaction rate) for display.

2. **Per-Frame Aesthetic Scoring (`NeuralExplainableAdEngine.analyze`, lines 588–602)**
   - Every frame in `bundle.timeline` is scored across 4 dimensions (`0–100`):
     - `Neural Composition & Saliency` (weight `0.30`): ViT `[CLS]` norm proxy (or `65.0`).
     - `Contrast & Visual Clarity` (weight `0.25`): `clip(gray.std() * 1.45, 25.0, 96.0)`.
     - `Subject Sharpness` (weight `0.25`): `clip(cv2.Laplacian(gray, CV_64F).var() / 8.0, 20.0, 98.0)`.
     - `Color Harmony & Vibrancy` (weight `0.20`): `clip(100.0 - |mean_HSV_saturation - 125.0| * 0.6, 30.0, 95.0)`.
   - Each frame's composite score is the weighted sum of those 4 values; `aesthetic_breakdown` is the mean of each dimension across all `timeline` frames.

3. **Explainable Additive Attribution (lines 611–683)**
   - Starts from `BASELINE = 50.0` and sums signed point contributions (`contrib`), then clips to `[5.0, 98.0]`.

4. **Safety & Compliance Audits + Recommendations (lines 699–781)**
   - Builds 6 audit rows (`PASS`, `REVIEW`, `FAIL`, or `N/A`) and generates `recommendations`.

5. **Visualization & Export (lines 812–940)**
   - Selects `peak_frame` (highest-composite frame within `t < 3.0s` for video, or the single frame for image).
   - Generates the ViT attention overlay, 2-panel aesthetic/attribution bar chart (`plot_contributions`), temporal retention line chart (`plot_frame_timeline`), token highlighter (`highlight_copy`), Markdown summary (`summary_md`), and downloadable JSON report.

---

## 5. Exact Line-by-Line Calculation of the Audit Summary

Each line in the **Neural Prediction & Audit Summary** panel is produced in `analyze_creative_neural` (lines 908–933) from `AdAuditResult`:

### 1. `Compute Engine: CPU (PyTorch ViT Active)`
- **Code:** `DEVICE.upper()` + `" (PyTorch ViT Active)"` if `TORCH_AVAILABLE and vision_backbone.vit_model` else `" (Neural CV Mode)"`.
- Shows `CPU` or `CUDA`, and confirms whether `timm`'s `vit_tiny_patch16_224` loaded successfully.

### 2. `Neural Virality Score: <score> / 100 — <band>`
- **Formula:**
  $$\text{Score} = \text{clip}\left(50.0 + \sum_{k} C_k,\; 5.0,\; 98.0\right)$$
- **All possible terms $C_k$ in `contrib`:**
  - **4 Aesthetic Dimensions:** $w_k \times (\text{mean\_dimension\_score}_k - 50.0)$ using weights `0.30`, `0.20`, `0.25`, `0.25`.
  - **Hook Temporal Pacing** *(video only)*: $w_{\text{hook}} \times (\text{hook\_pacing} - 50.0)$, where $w_{\text{hook}} = 0.15$ for `TikTok / Reels` & `YouTube Shorts`, else $0.05$.
  - **Neural CTA Strength** *(if CTA provided)*: `+3.5` if `cta_text` matches `CTA_PHRASES`, else `+1.5`.
  - **Text Conciseness** *(if headline or copy provided)*: `+2.0` if `5 <= word_count <= 35`, `-2.5` if `word_count > 60`, else `0.0`.
  - **Short-Form Video Bonuses/Penalties** *(only when `platform` is `TikTok / Reels` or `YouTube Shorts`)*:
    - `Seamless Loop Bonus`: `+4.0` if `loop_prob > 75.0`
    - `Loop Discontinuity`: `-2.0` if `loop_prob < 35.0`
    - `1.5s Thumb-Stop Acceleration`: `+3.5` if `thumb_stop > 70.0`
    - `1.5s Thumb-Stop Lag`: `-3.0` if `thumb_stop < 35.0`
    - `Share / DM Propensity`: `+3.0` if copy contains a share trigger word, else `0.0`
  - **Safe-Zone UI Penalty:** `-3.0` if `safe_zone_occluded` is `True`.
- **Score Bands:**
  - `>= 70.0`: `High Virality Potential (Neural Score >= 70)`
  - `55.0 – 69.9`: `Moderate Virality Potential (55-69)`
  - `< 55.0`: `Low Virality Potential (< 55)`

### 3. `3-Second Hook Strength: <score> / 100` *(Video only)*
- **Formula (lines 687–691):**
  $$\text{Hook Strength} = \text{clip}\left(0.70 \times \overline{\text{composite}}_{t < 3.0\text{s}} + 0.30 \times \text{hook\_pacing},\; 0,\; 100\right)$$
- Where `hook_pacing = clip(mean(|gray_i - gray_{i-1}|) * 3.0, 0, 100)` across `64 × 64` grayscale frames sampled at `~4 fps` in `t < 3.0s`.

### 4. `1.5s Thumb-Stop Acceleration: <score> / 100 (<badge>)` *(Video only)*
- **Formula (lines 414–417, 635–637):**
  - Uses `64 × 64` grayscale frames sampled at `~4 fps` in `t < 1.5s`:
    $$\text{thumb\_stop} = \text{clip}\left(\text{mean}\left(|G_i - G_{i-1}|\right) \times 3.5,\; 0.0,\; 100.0\right)$$
- **Badge:**
  - `> 65.0`: `⚡ High Thumb-Stop Velocity`
  - `<= 65.0`: `🐢 Slow Acceleration (Swipe-away risk)`

### 5. `Seamless Loop Probability (Re-watch %): <prob>% (<badge>)` *(Video only)*
- **Formula (lines 419–426, 639–644):**
  - Compares the very first frame (`first_frames_gray[0]`) and very last frame (`last_frames_gray[-1]`) at `64 × 64` grayscale:
    $$\text{loop\_diff} = \text{clip}\left(\text{mean}(|\text{end\_frame} - \text{start\_frame}|),\; 0.0,\; 100.0\right)$$
    $$\text{loop\_prob} = \text{clip}\left(100.0 - (\text{loop\_diff} \times 2.2),\; 10.0,\; 99.0\right)$$
  - A reading of `10.0%` means the pixel delta between start and end is `>= 40.91` (hitting the `10.0%` clip floor — a hard visual cut).
- **Badge:**
  - `> 75.0`: `🔥 Excellent (Seamless Re-watch Loop)`
  - `> 45.0`: `⚠️ Moderate Loop Match`
  - `<= 45.0`: `❌ High Boundary Cut (Low Re-watch likelihood)`

### 6. `Predicted Share / DM Propensity Index: <score> / 100`
- **Formula (lines 658–663):**
  - Scans `combined_text` (`headline | ad_copy | cta_text`) for whole-word matches in:
    `["send", "share", "tag", "save", "secret", "hack", "friend", "try this", "did you know"]`.
  - Match found → `82.0 / 100` (and `+3.0` pts on short-form platforms).
  - No match (including `Visual-only` mode) → `54.0 / 100` (`+0.0` pts).

### 7. `Platform Safe-Zone UI Compliance: <badge>`
- **Formula (lines 665–675, 915):**
  - Resizes `bundle.keyframes[0]` to `256 × 256` grayscale and runs `cv2.Canny(gray, 80, 180) > 0`.
  - Computes edge density (%) in two 9:16 overlay zones:
    - **Bottom 22%** (caption area): `edges[200:256, :].mean() * 100` (occluded if `> 18.0%`)
    - **Right 18%** (action icons area): `edges[120:230, 210:256].mean() * 100` (occluded if `> 20.0%`)
  - If neither exceeds its threshold → `✅ Clear of 9:16 Platform Overlay`; otherwise `❌ Warning: Collides with UI Buttons / Caption` (and `-3.0` pts).

### 8. `Compliance & Safety Verdict: <verdict>`
- **Formula (lines 777–781):**
  - Aggregates the 6 rows of `safety_checks`:
    - Any row `FAIL` → `POLICY VIOLATION DETECTED`
    - Else any row `REVIEW` → `HUMAN REVIEW RECOMMENDED`
    - Else → `APPROVED - NO ISSUES DETECTED`

### 9. `Modality: <mode> | Target Placement: <platform>`
- `Modality`: `"Visual-only"` if `headline`, `ad_copy`, and `cta_text` are all empty; otherwise `"Multimodal Neural (<present fields>)"`.
- `Target Placement`: Value selected in `platform_input` (defaults to `"TikTok / Reels"`).

### 10. `Strategic Recommendations`
- Rule-based list (`lines 750–768`) triggered by:
  - Policy check `FAIL` or `REVIEW`
  - Visual clutter `REVIEW` (any keyframe's Canny `100, 200` edge density `> 20%`)
  - Empty `cta_text` → `"Include a clear call-to-action (CTA) to maximize conversion click-through rates."`
  - `safe_zone_occluded == True`
  - If none trigger → `"Creative passes automated neural and compliance checks. Recommended for deployment."`

---

## 6. Known Caveats & Next Steps for the Incoming Developer

When extending or productionizing this codebase, note these current implementation details in `app.py`:
1. **ViT Composition Score is a Modulo Proxy:** `compute_neural_aesthetics` uses `40.0 + (energy % 45.0)` on the `[CLS]` L2 norm (line 216), and computes `entropy` (line 215) without using it. Replace this with a calibrated linear probe or aesthetic head trained on creative quality data.
2. **Unused Attention Hook:** `extract_vit_attention_map` registers a forward hook on `blocks[-1].attn` (lines 177–185), but actually builds the heatmap from `forward_features` `[CLS]`-to-patch cosine similarity (lines 189–196). Either extract true multi-head attention rollout from the hook or remove the unused hook to avoid redundant forward passes.
3. **Static `PASS` Placeholders in Safety Table:** `NSFW / Violence / Safety` (lines 703–708) and `WCAG Text / Color Contrast` (lines 729–734) currently emit hardcoded `PASS` rows rather than running an image safety classifier or computing actual luminance percentiles.
4. **Safe-Zone Check Scope:** The 9:16 UI occlusion check (line 667) inspects only `bundle.keyframes[0]` rather than all keyframes across the video.
