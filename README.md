# Neural Explainable Ad Virality & Brand Safety Studio (v2.0)

This project is a deep learning & neural network implementation of the **Explainable Ad Virality & Brand Safety Studio**, replacing heuristic estimation with neural architectures while retaining total model explainability, attribution, and an identical user interface.

---

## 1. Key Neural Architectures & Models

| Capability | Neural Architecture / Model | Role in the Studio |
| :--- | :--- | :--- |
| **Visual Explainability (Attention Map)** | **Vision Transformer (ViT)** (`vit_tiny_patch16_224` via `timm` / `torchvision`) | Extracts self-attention weights and cosine similarity between the `[CLS]` token and 196 patch tokens ($14 \times 14$ grid), visualizing what image regions drive visual attention. |
| **Multimodal Aesthetics & Quality** | **Pretrained ViT / Deep Feature Embeddings** | Measures feature energy, sharpness, contrast, and color vibrancy using normalized neural representations. |
| **Policy & Claims Compliance** | **DistilBERT Zero-Shot Classification** (`typeform/distilbert-base-uncased-mnli`) | Evaluates advertising text and headlines against prohibited policy categories (misleading claims, cure promises, get-rich schemes). |
| **Temporal Hook Modeling** | **Deep L1 Temporal Variance & Frame Sequencing** | Evaluates motion dynamics and pacing across the critical first 3 seconds of video creatives. |
| **URL Streaming & Public Metrics** | **`yt-dlp` Media Ingestion Engine** | Downloads YouTube and Instagram creatives and pulls audience performance metrics (Views, Likes, Comments, Engagement Rate %). |

---

## 2. Setup & Installation

### Option A: Running in WSL (Linux) — Recommended

1. Open your terminal in WSL:
   ```bash
   cd /mnt/c/Users/sarat/.gemini/antigravity/scratch/explainable-ad-studio-neural
   ```

2. Install the neural dependencies:
   ```bash
   pip install -r requirements.txt --break-system-packages
   ```

3. Launch the studio:
   ```bash
   python3 app.py
   ```

4. Open `http://localhost:7860` in your browser.

---

### Option B: Running in Windows
```powershell
cd C:\Users\sarat\.gemini\antigravity\scratch\explainable-ad-studio-neural
python -m pip install -r requirements.txt
python app.py
```

---

## 3. Supported Creative Input Formats
- **Static Images:** `.jpg`, `.png`, `.webp`
- **Video Creatives:** `.mp4`, `.mov`, `.webm`
- **Social Media Links:** YouTube (Videos, Shorts) and Instagram (Reels, Posts) with audience performance metrics.

---

## 4. Technical Documentation
For full mathematical formulations, model architecture diagrams, and metric derivations, read [NEURAL_ARCHITECTURE.md](NEURAL_ARCHITECTURE.md).
