# 🔄 DeepTrace — System Architecture Flowcharts

> Visual flowcharts showing how every file connects in the DeepTrace platform.

---

## 1. Complete System Overview

```mermaid
graph TB
    subgraph USER["👤 User"]
        U1["Upload Image/Video"]
        U2["View Results"]
    end

    subgraph FRONTEND["🎨 Streamlit Frontend (Port 8501)"]
        APP["app.py<br/>Entry Point + Sidebar"]
        P1["pages/1_Image_Analysis.py<br/>Image Upload & Detection"]
        P2["pages/2_Video_Analysis.py<br/>Video Frame-by-Frame"]
        P3["pages/3_Live_Webcam.py<br/>Camera Capture"]
        P4["pages/4_History.py<br/>Session History"]
        P5["pages/5_About.py<br/>Documentation"]
        CSS["assets/style.css<br/>Dark Theme CSS"]
        VB["components/verdict_badge.py<br/>Verdict Display + Metrics"]
        HV["components/heatmap_viewer.py<br/>Grad-CAM Tabs + Timeline"]
    end

    subgraph ENGINE["🧠 AI Model Layer"]
        IE["inference/engine.py<br/>InferenceEngine (Main Entry)"]
        GC["inference/gradcam.py<br/>Grad-CAM Heatmap Generator"]
        DS["model/dual_stream.py<br/>DualStreamNet v1.1"]
        EB["model/efficientnet_branch.py<br/>EfficientNet-B0 Wrapper"]
        FC["model/frequency_cnn.py<br/>FrequencyCNN (5-layer)"]
        FD["preprocessing/face_detector.py<br/>MTCNN Face Detection"]
        FFT["preprocessing/fft_transform.py<br/>2D FFT Magnitude Map"]
        TR["preprocessing/transforms.py<br/>ImageNet Normalisation"]
        W["weights/deeptrace_dualstream_v1.pth<br/>Trained Model (21 MB)"]
    end

    subgraph BACKEND["🌐 FastAPI Backend (Port 8000)"]
        MAIN["main.py<br/>App Factory + Lifespan"]
        CFG["config.py<br/>Environment Config"]
        DR["routers/detect.py<br/>POST /detect/image"]
        AR["routers/auth.py<br/>JWT Auth Endpoints"]
        HR["routers/history.py<br/>Analysis History"]
        SEC["core/security.py<br/>bcrypt + JWT"]
        AUTH["core/auth.py<br/>Token Dependency"]
        DB["models/database.py<br/>SQLite + SQLAlchemy"]
        UM["models/user.py<br/>User ORM"]
        AM["models/analysis.py<br/>Analysis ORM"]
        RM["models/result.py<br/>DetectionResult ORM"]
        SCH["schemas/__init__.py<br/>Pydantic Models"]
    end

    U1 --> APP
    APP --> P1 & P2 & P3 & P4 & P5
    CSS -.-> APP & P1 & P2 & P3 & P4 & P5
    P1 & P2 & P3 --> IE
    P1 & P2 --> VB & HV
    IE --> DS & FD & FFT & TR & GC
    DS --> EB & FC
    IE --> W
    U2 --> VB & HV

    MAIN --> CFG & DR & AR & HR & DB
    DR --> IE
    AR --> SEC & AUTH
    HR --> DB
    DR & HR --> AM & RM
    AR --> UM
    MAIN --> W

    style USER fill:#1E293B,stroke:#60A5FA,color:#E2E8F0
    style FRONTEND fill:#0F172A,stroke:#3B82F6,color:#E2E8F0
    style ENGINE fill:#0F172A,stroke:#8B5CF6,color:#E2E8F0
    style BACKEND fill:#0F172A,stroke:#10B981,color:#E2E8F0
```

---

## 2. Image Analysis Flow (File-by-File)

```mermaid
flowchart TD
    A["👤 User uploads image<br/><b>Browser → localhost:8501</b>"] --> B

    B["📄 <b>streamlit_app/app.py</b><br/>Loads page config, CSS, sidebar<br/>Caches InferenceEngine"] --> C

    C["📄 <b>pages/1_Image_Analysis.py</b><br/>File uploader widget<br/>Validates size ≤ 20MB"] --> D

    D{"🔄 Load Engine<br/>(cached)"}
    D -->|"Tier 1"| D1["📄 <b>backend/config.py</b><br/>MODEL_WEIGHTS_PATH<br/>DEVICE setting"]
    D -->|"Tier 2 fallback"| D2["Direct path:<br/>ai_model/weights/<br/>deeptrace_dualstream_v1.pth"]
    D1 --> E
    D2 --> E

    E["📄 <b>inference/engine.py</b><br/>InferenceEngine.__init__()<br/>Loads model + weights"] --> F

    F["📄 <b>model/dual_stream.py</b><br/>DualStreamNet(pretrained=True)<br/>Builds both branches + classifier"]
    F --> F1["📄 <b>model/efficientnet_branch.py</b><br/>EfficientNet-B0 from torchvision<br/>Freezes blocks 1-4"]
    F --> F2["📄 <b>model/frequency_cnn.py</b><br/>FrequencyCNN(out_features=128)<br/>5-layer padded CNN"]

    E --> G["📄 <b>weights/deeptrace_dualstream_v1.pth</b><br/>torch.load() → model.load_state_dict()"]

    G --> H["engine.analyse_image() called"]

    H --> I["📄 <b>preprocessing/face_detector.py</b><br/>MTCNN.detect() → face bounding box<br/>Crop face → 256×256"]

    I --> J["📄 <b>preprocessing/transforms.py</b><br/>Resize(256) → ToTensor()<br/>Normalize(ImageNet mean/std)<br/>→ RGB tensor (1,3,256,256)"]

    I --> K["📄 <b>preprocessing/fft_transform.py</b><br/>Grayscale → FFT2D → fftshift<br/>log(1+|F|) → Normalize<br/>→ FFT tensor (1,1,256,256)"]

    J --> L["📄 <b>model/dual_stream.py</b><br/>forward(rgb_tensor, fft_tensor)<br/>RGB→1280d, FFT→128d, Cat→1408d<br/>Classifier→Sigmoid→Score"]
    K --> L

    L --> M["📄 <b>inference/gradcam.py</b><br/>Hook on EfficientNet last layer<br/>Backward pass → gradient weights<br/>Weighted activation maps → heatmap"]

    L --> N["📄 <b>preprocessing/fft_transform.py</b><br/>Anomaly detection: pixels > μ+2.5σ<br/>Red overlay on anomalous frequencies"]

    M --> O["Return Result Dict:<br/>verdict, score, confidence,<br/>heatmap, fft_map, fft_anomaly,<br/>latency_ms, face_detected"]

    N --> O

    O --> P["📄 <b>components/verdict_badge.py</b><br/>render_verdict_badge()<br/>render_metrics_row()<br/>render_confidence_gauge()"]

    O --> Q["📄 <b>components/heatmap_viewer.py</b><br/>render_heatmap_viewer()<br/>Tabs: Grad-CAM / FFT / Original"]

    P --> R["👤 User sees verdict,<br/>heatmap, FFT analysis"]
    Q --> R

    style A fill:#1E293B,stroke:#60A5FA,color:#E2E8F0
    style R fill:#1E293B,stroke:#10B981,color:#E2E8F0
    style G fill:#1E293B,stroke:#F59E0B,color:#E2E8F0
    style L fill:#1E293B,stroke:#8B5CF6,color:#E2E8F0
```

---

## 3. Video Analysis Flow (File-by-File)

```mermaid
flowchart TD
    A["👤 User uploads video<br/><b>MP4/AVI/MOV/MKV/WebM ≤ 500MB</b>"] --> B

    B["📄 <b>pages/2_Video_Analysis.py</b><br/>st.file_uploader()<br/>User sets: sample_rate, max_frames"] --> C

    C["📹 <b>OpenCV VideoCapture</b><br/>Read total_frames, fps, duration<br/>Calculate frame_interval = fps/sample_rate"] --> D

    D["🔄 <b>Frame Loop</b><br/>Extract frame every N frames<br/>Convert BGR→RGB"]

    D --> E["📄 <b>inference/engine.py</b><br/>engine.analyse_video_frame(frame_rgb)<br/>Lightweight: no heatmap per frame"]

    E --> F{"Score > 0.4?"}
    F -->|"Yes"| G["💾 Save to suspicious_frames list<br/>Store: frame_rgb, timestamp, score"]
    F -->|"No"| H["📊 Store: timestamp, score, verdict<br/>in scores_timeline list"]
    G --> H

    H --> I{"More frames<br/>to analyse?"}
    I -->|"Yes"| D
    I -->|"No"| J

    J["📊 <b>Aggregate Results</b><br/>avg_score, max_score, fake_count<br/>fake_pct = fake_count / total"]

    J --> K{"fake_pct > 30%?"}
    K -->|"Yes"| K1["Verdict: FAKE"]
    K -->|"No"| K2{"fake_pct > 10%<br/>or avg > 0.45?"}
    K2 -->|"Yes"| K3["Verdict: INCONCLUSIVE"]
    K2 -->|"No"| K4["Verdict: REAL"]

    K1 & K3 & K4 --> L

    L["📄 <b>components/verdict_badge.py</b><br/>Overall verdict + confidence gauge"]

    L --> M["📄 <b>components/heatmap_viewer.py</b><br/>render_video_timeline(scores)<br/>Plotly chart: score vs time"]

    M --> N["🔬 <b>Top 6 Suspicious Frames</b><br/>Sort by score descending"]

    N --> O["📄 <b>inference/engine.py</b><br/>engine.analyse_image(frame)<br/>Full analysis WITH heatmap + FFT"]

    O --> P["📊 Display per suspicious frame:<br/>Original | Grad-CAM | FFT Anomaly<br/>Score, Confidence, Verdict, Face"]

    P --> Q["📥 <b>CSV Export</b><br/>pandas DataFrame → download button<br/>Frame-by-frame results table"]

    style A fill:#1E293B,stroke:#818CF8,color:#E2E8F0
    style E fill:#1E293B,stroke:#8B5CF6,color:#E2E8F0
    style G fill:#1E293B,stroke:#EF4444,color:#E2E8F0
    style Q fill:#1E293B,stroke:#10B981,color:#E2E8F0
```

---

## 4. DualStreamNet Model Architecture

```mermaid
flowchart TD
    INPUT["🖼️ Face Crop (256×256×3)"]

    INPUT --> RGB_PIPE["📄 <b>transforms.py</b><br/>RGB Pipeline:<br/>Resize(256) → ToTensor()<br/>Normalize(ImageNet)"]
    INPUT --> FFT_PIPE["📄 <b>fft_transform.py</b><br/>FFT Pipeline:<br/>Grayscale → FFT2D → fftshift<br/>log(1+|F|) → Normalize"]

    RGB_PIPE --> RGB_T["Tensor: (1, 3, 256, 256)"]
    FFT_PIPE --> FFT_T["Tensor: (1, 1, 256, 256)"]

    RGB_T --> BRANCH_A
    FFT_T --> BRANCH_B

    subgraph BRANCH_A["📄 efficientnet_branch.py — Spatial Branch"]
        EA1["EfficientNet-B0<br/>(ImageNet pretrained)"]
        EA2["Blocks 1-4: FROZEN ❄️"]
        EA3["Blocks 5-7: TRAINABLE 🔥"]
        EA4["AdaptiveAvgPool2d(1)"]
        EA5["Output: 1280-dim vector"]
        EA1 --> EA2 --> EA3 --> EA4 --> EA5
    end

    subgraph BRANCH_B["📄 frequency_cnn.py — Frequency Branch"]
        FB1["Block1: Conv(1→32)×2 + MaxPool"]
        FB2["Block2: Conv(32→64)×2 + MaxPool"]
        FB3["Block3: Conv(64→128)×2 + MaxPool"]
        FB4["Block4: Conv(128→128)"]
        FB5["AdaptiveAvgPool + Dropout(0.2)"]
        FB6["Output: 128-dim vector"]
        FB1 --> FB2 --> FB3 --> FB4 --> FB5 --> FB6
    end

    EA5 --> CONCAT
    FB6 --> CONCAT

    subgraph CLASSIFIER["📄 dual_stream.py — Classifier Head"]
        CONCAT["Concatenation<br/>[1280 + 128] = 1408-dim"]
        FC1["FC(1408→512) → BatchNorm → ReLU → Dropout(0.5)"]
        FC2["FC(512→256) → ReLU → Dropout(0.3)"]
        FC3["FC(256→1) → Sigmoid"]
        CONCAT --> FC1 --> FC2 --> FC3
    end

    FC3 --> SCORE["Score ∈ [0, 1]"]

    SCORE --> V1{"< 0.45"}
    SCORE --> V2{"0.45 - 0.55"}
    SCORE --> V3{"> 0.55"}

    V1 --> REAL["🟢 REAL<br/>Authentic Content"]
    V2 --> INC["🟡 INCONCLUSIVE<br/>Insufficient Evidence"]
    V3 --> FAKE["🔴 FAKE<br/>AI-Generated Detected"]

    style BRANCH_A fill:#0F172A,stroke:#3B82F6,color:#E2E8F0
    style BRANCH_B fill:#0F172A,stroke:#818CF8,color:#E2E8F0
    style CLASSIFIER fill:#0F172A,stroke:#10B981,color:#E2E8F0
    style REAL fill:#052E16,stroke:#16A34A,color:#E2E8F0
    style INC fill:#1C1917,stroke:#D97706,color:#E2E8F0
    style FAKE fill:#1C1917,stroke:#DC2626,color:#E2E8F0
```

---

## 5. Backend API Flow

```mermaid
flowchart TD
    CLIENT["🌐 API Client<br/>POST /api/v1/detect/image"]
    
    CLIENT --> MAIN["📄 <b>backend/main.py</b><br/>FastAPI app<br/>CORS + static files"]

    MAIN -->|"Startup"| LIFE["Lifespan Context:<br/>1. init_db()<br/>2. Load InferenceEngine<br/>3. set_inference_engine()"]

    LIFE --> CFG["📄 <b>config.py</b><br/>MODEL_WEIGHTS_PATH<br/>DEVICE, SECRET_KEY"]
    LIFE --> DBINIT["📄 <b>models/database.py</b><br/>create_all() tables"]

    CLIENT -->|"/auth/*"| AUTH_R["📄 <b>routers/auth.py</b><br/>register / login / refresh / me"]
    AUTH_R --> SEC["📄 <b>core/security.py</b><br/>bcrypt hash + JWT sign"]
    AUTH_R --> USER_M["📄 <b>models/user.py</b><br/>User ORM model"]
    AUTH_R --> SCH["📄 <b>schemas/__init__.py</b><br/>UserCreate, TokenResponse"]

    CLIENT -->|"/detect/image"| DET_R["📄 <b>routers/detect.py</b><br/>Validate file type/size<br/>Save to uploads/"]
    DET_R --> AUTH_D["📄 <b>core/auth.py</b><br/>get_optional_user()<br/>JWT dependency"]
    DET_R --> IE["📄 <b>inference/engine.py</b><br/>engine.analyse_image()"]
    DET_R --> AN_M["📄 <b>models/analysis.py</b><br/>Create Analysis record"]
    DET_R --> RES_M["📄 <b>models/result.py</b><br/>Create DetectionResult"]
    DET_R --> SAVE["Save heatmap → static/heatmaps/<br/>Save FFT → static/fft/"]
    DET_R --> RESP["📄 <b>schemas/__init__.py</b><br/>DetectionResponse"]

    CLIENT -->|"/history"| HIST_R["📄 <b>routers/history.py</b><br/>List/Get analyses"]
    HIST_R --> AN_M
    HIST_R --> RES_M

    RESP --> CLIENT2["🌐 JSON Response:<br/>verdict, score, confidence,<br/>heatmap_url, fft_url"]

    style CLIENT fill:#1E293B,stroke:#60A5FA,color:#E2E8F0
    style CLIENT2 fill:#1E293B,stroke:#10B981,color:#E2E8F0
    style IE fill:#1E293B,stroke:#8B5CF6,color:#E2E8F0
```

---

## 6. File Dependency Map

```mermaid
graph LR
    subgraph WEIGHTS["💾 Trained Weights"]
        W["deeptrace_dualstream_v1.pth"]
    end

    subgraph CONFIG["⚙️ Configuration"]
        CFG["backend/config.py"]
    end

    subgraph MODEL["🧠 Model Files"]
        DS["dual_stream.py"]
        EB["efficientnet_branch.py"]
        FC["frequency_cnn.py"]
    end

    subgraph PREPROCESS["🔧 Preprocessing"]
        FD["face_detector.py"]
        FFT["fft_transform.py"]
        TR["transforms.py"]
    end

    subgraph INFERENCE["⚡ Inference"]
        IE["engine.py"]
        GC["gradcam.py"]
    end

    subgraph PAGES["📑 Streamlit Pages"]
        P1["Image_Analysis.py"]
        P2["Video_Analysis.py"]
        P3["Live_Webcam.py"]
    end

    subgraph COMPONENTS["🎨 UI Components"]
        VB["verdict_badge.py"]
        HV["heatmap_viewer.py"]
    end

    subgraph BACKEND_R["🌐 Backend"]
        DR["detect.py"]
        MAIN["main.py"]
    end

    CFG --> IE
    CFG --> MAIN
    W --> IE
    W --> MAIN

    DS --> EB
    DS --> FC
    IE --> DS
    IE --> FD
    IE --> FFT
    IE --> TR
    IE --> GC
    GC --> DS

    P1 --> IE
    P2 --> IE
    P3 --> IE
    MAIN --> IE
    DR --> IE

    P1 --> VB & HV
    P2 --> VB & HV
    P3 --> VB & HV

    style WEIGHTS fill:#1C1917,stroke:#F59E0B,color:#E2E8F0
    style MODEL fill:#0F172A,stroke:#8B5CF6,color:#E2E8F0
    style INFERENCE fill:#0F172A,stroke:#3B82F6,color:#E2E8F0
    style PAGES fill:#0F172A,stroke:#60A5FA,color:#E2E8F0
    style COMPONENTS fill:#0F172A,stroke:#10B981,color:#E2E8F0
    style BACKEND_R fill:#0F172A,stroke:#10B981,color:#E2E8F0
```

---

## 7. Training Pipeline Flow

```mermaid
flowchart TD
    A["📄 <b>train_local.py</b><br/>Entry point for training"] --> B

    B["📦 <b>KaggleHub</b><br/>Auto-download 140k Real vs Fake Faces<br/>dataset → local cache"] --> C

    C["📂 <b>Dataset Structure</b><br/>train/ (real/ + fake/)<br/>valid/ (real/ + fake/)<br/>test/ (real/ + fake/)"] --> D

    D["🔄 <b>DataLoader</b><br/>Batch size: 16<br/>Augmentation: Flip, Jitter,<br/>Blur, Erasing, JPEG"] --> E

    E["🧠 <b>DualStreamNet</b><br/>dual_stream.py<br/>Forward pass → logits"] --> F

    F["📉 <b>BCEWithLogitsLoss</b><br/>+ Label Smoothing (0.05)"] --> G

    G["⬆️ <b>Backward Pass</b><br/>AMP scaler.scale(loss).backward()<br/>Gradient clipping (max_norm=1.0)"] --> H

    H["📊 <b>AdamW Optimizer</b><br/>Backbone LR: 5e-5<br/>Head LR: 1e-3<br/>Weight decay: 1e-2"] --> I

    I["📈 <b>LR Scheduler</b><br/>Warmup (3 epochs, linear)<br/>→ CosineAnnealing"] --> J

    J["🔁 <b>EMA Update</b><br/>Decay: 0.999<br/>Exponential Moving Average<br/>of model weights"] --> K

    K["✅ <b>Validation</b><br/>Every epoch: compute val_loss<br/>Track best model"] --> L

    L{"val_loss improved?"}
    L -->|"Yes"| M["💾 Save best model<br/>→ deeptrace_dualstream_v1.pth"]
    L -->|"No"| N{"patience > 10?"}
    N -->|"Yes"| O["🛑 Early Stop"]
    N -->|"No"| D

    M --> D

    O --> P["📊 <b>Generate Plots</b><br/>training_curves, confusion_matrix,<br/>ROC/PR, t-SNE, Grad-CAM samples,<br/>FFT comparison, score distribution"]

    P --> Q["💾 <b>Save to</b><br/>ai_model/weights/ (production)<br/>notebooks/training_plots/ (visuals)"]

    style A fill:#1E293B,stroke:#F59E0B,color:#E2E8F0
    style M fill:#052E16,stroke:#16A34A,color:#E2E8F0
    style O fill:#1C1917,stroke:#EF4444,color:#E2E8F0
    style Q fill:#1E293B,stroke:#10B981,color:#E2E8F0
```

---

## Quick Reference: Which File Does What?

| File | Role | Called By |
|------|------|-----------|
| `streamlit_app/app.py` | Entry point, sidebar, page config | User runs `streamlit run` |
| `pages/1_Image_Analysis.py` | Image upload + detection UI | Sidebar navigation |
| `pages/2_Video_Analysis.py` | Video upload + frame analysis UI | Sidebar navigation |
| `pages/3_Live_Webcam.py` | Camera capture UI | Sidebar navigation |
| `components/verdict_badge.py` | Verdict display, metrics, gauge | Image/Video/Webcam pages |
| `components/heatmap_viewer.py` | Grad-CAM tabs, Plotly timeline | Image/Video pages |
| `backend/main.py` | FastAPI factory, model loading | `uvicorn backend.main:app` |
| `backend/config.py` | Paths, secrets, device config | main.py, all pages |
| `backend/routers/detect.py` | POST /detect/image endpoint | HTTP clients |
| `backend/routers/auth.py` | JWT register/login/refresh | HTTP clients |
| `backend/routers/history.py` | GET /history endpoints | HTTP clients |
| `inference/engine.py` | **Central orchestrator** — loads model, runs inference | All pages + backend |
| `inference/gradcam.py` | Heatmap generation | engine.py |
| `model/dual_stream.py` | Main DualStreamNet architecture | engine.py |
| `model/efficientnet_branch.py` | RGB branch (EfficientNet-B0) | dual_stream.py |
| `model/frequency_cnn.py` | FFT branch (5-layer CNN) | dual_stream.py |
| `preprocessing/face_detector.py` | MTCNN face crop | engine.py |
| `preprocessing/fft_transform.py` | FFT magnitude map + anomaly | engine.py |
| `preprocessing/transforms.py` | ImageNet normalisation | engine.py |
| `weights/deeptrace_dualstream_v1.pth` | Trained model weights (21 MB) | engine.py via config |
| `train_local.py` | Training script | User runs manually |

---

*DeepTrace Architecture Flowcharts — April 2026*
