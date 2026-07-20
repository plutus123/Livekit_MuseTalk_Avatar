<p align="center">
  <h1 align="center">🎭 MuseTalk × LiveKit — Real-Time AI Avatar</h1>
  <p align="center">
    <em>Photorealistic lip-synced avatar conversations powered by latent diffusion, streamed in real-time over WebRTC.</em>
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10" />
  <img src="https://img.shields.io/badge/CUDA-11.7+-76B900?logo=nvidia&logoColor=white" alt="CUDA 11.7+" />
  <img src="https://img.shields.io/badge/LiveKit-WebRTC-FF5A5F?logo=webrtc&logoColor=white" alt="LiveKit" />
  <img src="https://img.shields.io/badge/OpenAI-GPT--4o-412991?logo=openai&logoColor=white" alt="OpenAI" />
  <img src="https://img.shields.io/badge/MuseTalk-1.5-blueviolet" alt="MuseTalk 1.5" />
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License" />
</p>

---

## What Is This?

This project combines **[MuseTalk](https://github.com/TMElyralab/MuseTalk)** — a state-of-the-art latent diffusion lip-sync model from Tencent — with **[LiveKit](https://livekit.io/)** real-time audio/video infrastructure and **[OpenAI](https://platform.openai.com/)** speech + language models to create a **fully interactive AI avatar** that:

1. **Listens** to you via OpenAI's `gpt-4o-transcribe` (Speech-to-Text)
2. **Thinks** using `gpt-4o-mini` (LLM)
3. **Speaks** back through `gpt-4o-mini-tts` (Text-to-Speech)
4. **Moves its lips** in real-time using MuseTalk's latent diffusion pipeline
5. **Streams** the avatar video + audio over WebRTC to any LiveKit client

All of this happens in a single, self-contained agent process.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🎬 **Real-Time Lip-Sync** | Latent diffusion generates lip movements at 25–30 FPS on a single GPU |
| 🗣️ **Natural Conversations** | Full-duplex voice with VAD-based turn-taking via Silero |
| 🧠 **AI-Powered Responses** | OpenAI GPT-4o-mini for intelligent, context-aware dialogue |
| 🔊 **High-Quality Speech** | OpenAI's `gpt-4o-mini-tts` with configurable voices (ash, coral, sage, etc.) |
| 📡 **WebRTC Streaming** | LiveKit handles all real-time transport — works in browsers, mobile apps, and custom clients |
| 🖼️ **Flexible Avatar Sources** | Create avatars from a single image or a short video clip |
| 🔇 **Noise Cancellation** | Built-in BVC noise cancellation for clean audio input |
| ⚡ **GPU Accelerated** | FP16 inference with CUDA, optimized memory management |

---

## 🏗️ Architecture

### High-Level Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                        LiveKit Room (WebRTC)                        │
│                                                                     │
│   ┌──────────┐         ┌──────────────┐         ┌──────────────┐   │
│   │  User's  │  audio  │   AI Agent   │  video  │  User's      │   │
│   │  Mic     │ ──────► │   Process    │ ──────► │  Screen      │   │
│   └──────────┘         │              │  audio  │              │   │
│                        │              │ ──────► │              │   │
│                        └──────────────┘         └──────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### Agent Internal Pipeline

```
User Speech (microphone)
    │
    ▼
┌────────────────────────────────┐
│  Silero VAD                    │  ← Voice Activity Detection
│  + BVC Noise Cancellation      │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────┐
│  OpenAI STT (gpt-4o-transcribe)│  ← Speech → Text
└────────────┬───────────────────┘
             │ transcript
             ▼
┌────────────────────────────────┐
│  OpenAI LLM (gpt-4o-mini)     │  ← Text → Response
└────────────┬───────────────────┘
             │ response text
             ▼
┌────────────────────────────────┐
│  OpenAI TTS (gpt-4o-mini-tts) │  ← Text → Speech Audio
└────────────┬───────────────────┘
             │ audio stream (24kHz)
             ├──────────────────────────► LiveKit Audio Track
             │                            (immediate playback)
             ▼
┌────────────────────────────────┐
│  Resample 24kHz → 16kHz       │
│  Buffer (0.5s chunks)         │
└────────────┬───────────────────┘
             │
             ▼
┌────────────────────────────────────────────────────────────┐
│                  MuseTalk Lip-Sync Pipeline                 │
│                                                            │
│  Audio ──► Whisper ──► Positional ──► UNet ──► VAE ──► Frame│
│  (16kHz)   Encoder     Encoding      (latent   Decoder     │
│                                      diffusion)            │
│                                                            │
│  Pre-computed latents + masks + coords from avatar prep    │
│                              │                             │
│                              ▼                             │
│                    Blending with original frame             │
└────────────────────┬───────────────────────────────────────┘
                     │ lip-synced frames
                     ▼
              LiveKit Video Track
              (avatar_video → room)
```

### MuseTalk Inference Detail

```
Audio Chunk (0.5s @ 16kHz)
    │
    ▼
Whisper Encoder ──► Audio Features [1, seq_len, 384]
    │
    ▼
Positional Encoding (PE) ──► Encoded Features
    │
    ▼
UNet (cross-attention)
    │  ← Input: pre-computed avatar latent [1, 4, 32, 32]
    │  ← Condition: encoded audio features
    │
    ▼
Modified Latent [1, 4, 32, 32]
    │
    ▼
VAE Decoder ──► Reconstructed Face (256 × 256)
    │
    ▼
cv2.resize to bounding box ──► Mask-based blending ──► Final Frame
```

> **Note:** MuseTalk is *not* a diffusion model in the traditional sense — it performs **single-step latent inpainting** conditioned on audio, making it fast enough for real-time use.

---

## 📂 Project Structure

```
MuseTalk/
├── agent_with_avatar.py          # 🚀 Main entry point — LiveKit agent with avatar
├── prepare_avatar.py             # 🎭 Avatar preparation script (run before first use)
├── .env.local                    # 🔑 API keys and LiveKit credentials
├── requirements.txt              # 📦 Python dependencies
│
├── musetalk_livekit/             # 🔗 LiveKit ↔ MuseTalk integration layer
│   ├── __init__.py               #    Package exports
│   ├── avatar.py                 #    MuseTalkAvatar — model loading, inference, audio processing
│   └── session.py                #    AvatarSession — LiveKit video track publishing & frame loop
│
├── musetalk/                     # 🧠 Core MuseTalk engine (from TMElyralab)
│   ├── utils/
│   │   ├── utils.py              #    Model loading (VAE, UNet, PE)
│   │   ├── blending.py           #    Frame blending with masks
│   │   ├── preprocessing.py      #    Image reading and face detection
│   │   ├── audio_processor.py    #    Whisper feature extraction
│   │   ├── face_detection/       #    S3FD face detector
│   │   ├── face_parsing/         #    BiSeNet face parser
│   │   └── dwpose/               #    DWPose body estimation
│   ├── loss/                     #    Training losses (GAN, perceptual, sync)
│   └── whisper/                  #    Modified Whisper for audio features
│
├── models/                       # 🏋️ Pre-trained weights (~4GB, gitignored)
│   ├── musetalk/                 #    UNet + config (v1.0)
│   ├── musetalkV15/              #    UNet + config (v1.5)
│   ├── sd-vae-ft-mse/            #    Stable Diffusion VAE
│   ├── sd-vae -> sd-vae-ft-mse   #    Required symlink
│   ├── whisper/                  #    Whisper-tiny weights
│   ├── dwpose/                   #    DWPose weights
│   ├── face-parse-bisent/        #    Face parsing model
│   └── syncnet/                  #    SyncNet for lip-sync training
│
├── configs/                      # ⚙️ Configuration files
│   ├── inference/                #    Inference configs (test, realtime, per-avatar)
│   └── training/                 #    Training configs (stages, GPU, preprocessing)
│
├── data/                         # 📁 Input data
│   ├── video/                    #    Source videos for avatar preparation
│   ├── audio/                    #    Test audio clips
│   └── images/                   #    Source images for avatar preparation
│
├── results/                      # 📤 Output (gitignored)
│   └── v15/avatars/              #    Prepared avatar materials
│       └── <avatar_name>/
│           ├── full_imgs/        #    Extracted frames
│           ├── mask/             #    Face masks for blending
│           ├── latents.pt        #    Pre-computed VAE latents
│           ├── coords.pkl        #    Face bounding box coordinates
│           └── mask_coords.pkl   #    Mask coordinates
│
├── scripts/                      # 🛠️ Utility scripts
│   ├── inference.py              #    Standard inference
│   ├── realtime_inference.py     #    Real-time inference + avatar preparation
│   └── preprocess.py             #    Training data preprocessing
│
├── assets/                       #    Demo images and documentation figures
├── SETUP_GUIDE.md                #    Detailed installation guide
├── QUICK_REFERENCE.md            #    Quick command reference card
├── TROUBLESHOOTING_CHECKLIST.md  #    Debugging guide
└── LICENSE                       #    MIT License
```

---

## 🚀 Quick Start

### Prerequisites

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| **GPU** | NVIDIA 8GB VRAM | NVIDIA 12GB+ VRAM |
| **CUDA** | 11.7 | 12.1 |
| **Python** | 3.10 | 3.10 |
| **RAM** | 16GB | 32GB |
| **Disk** | 10GB free | 20GB free |
| **OS** | Ubuntu 20.04 / macOS | Ubuntu 22.04 |

You'll also need:
- A **[LiveKit Cloud](https://cloud.livekit.io/)** account (or self-hosted server)
- An **[OpenAI](https://platform.openai.com/)** API key with GPT-4o access

### 1. Clone & Setup Environment

```bash
git clone https://github.com/plutus123/Livekit_MuseTalk_Avatar.git
cd Livekit_MuseTalk_Avatar

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate

# Install PyTorch with CUDA
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118

# Install project dependencies
pip install -r requirements.txt
```

### 2. Download Model Weights

```bash
# Automatic download (~4GB total)
./download_weights.sh

# Create required symlink
cd models && ln -s sd-vae-ft-mse sd-vae && cd ..
```

<details>
<summary><b>Manual Download (if script fails)</b></summary>

Download these models and place them in the `models/` directory:

| Model | Source | Size | Path |
|-------|--------|------|------|
| MuseTalk UNet | [HuggingFace](https://huggingface.co/TMElyralab/MuseTalk) | ~3.4GB | `models/musetalk/` |
| MuseTalk v1.5 | [HuggingFace](https://huggingface.co/TMElyralab/MuseTalk) | ~3.4GB | `models/musetalkV15/` |
| SD VAE | [HuggingFace](https://huggingface.co/stabilityai/sd-vae-ft-mse) | ~334MB | `models/sd-vae-ft-mse/` |
| Whisper | [HuggingFace](https://huggingface.co/openai/whisper-tiny) | ~151MB | `models/whisper/` |
| DWPose | [HuggingFace](https://huggingface.co/yzd-v/DWPose) | — | `models/dwpose/` |
| Face Parser | [Google Drive](https://drive.google.com/file/d/154JgKpzCPW82qINcVieuPH3fZ2e0P812/view) | — | `models/face-parse-bisent/` |
| ResNet18 | [PyTorch](https://download.pytorch.org/models/resnet18-5c106cde.pth) | — | `models/face-parse-bisent/` |

</details>

### 3. Configure API Keys

Create a `.env.local` file in the project root:

```bash
# LiveKit credentials (from https://cloud.livekit.io)
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=your_api_key
LIVEKIT_API_SECRET=your_api_secret

# OpenAI API key
OPENAI_API_KEY=sk-your-openai-api-key
```

### 4. Prepare Your Avatar

Before running the agent, you must prepare avatar materials (latents, coordinates, masks) from a source video or image.

**From a video (recommended for natural head movement):**
```bash
python prepare_avatar.py \
  --avatar my_avatar \
  --video ./data/video/your_video.mp4
```

**From a single image:**
```bash
mkdir -p ./data/images/my_avatar
cp /path/to/your/avatar.png ./data/images/my_avatar/
python prepare_avatar.py \
  --avatar my_avatar \
  --video ./data/images/my_avatar \
  --image
```

> **Tips for best results:**
> - Clear frontal face, good lighting, no heavy shadows
> - 512×512+ resolution
> - Neutral expression works best
> - For video: 5–10 seconds, 25 FPS, minimal camera movement

### 5. Configure & Run the Agent

Edit `agent_with_avatar.py` (line ~545) to point to your prepared avatar:

```python
avatar_session = AvatarSession(
    avatar_id="my_avatar",                   # Must match the name you used in step 4
    video_path="./data/images/my_avatar",    # Path to source video/images
    fps=30,
    width=512,
    height=512,
)
```

Then start the agent:

```bash
# Development mode (verbose logging)
python agent_with_avatar.py dev

# Production mode
python agent_with_avatar.py start
```

### 6. Connect & Talk

Join the LiveKit room to interact with your avatar:

- **LiveKit Playground:** [https://agents-playground.livekit.io](https://agents-playground.livekit.io) — connect using your LiveKit project credentials
- **Custom Client:** Build your own using the [LiveKit SDK](https://docs.livekit.io/home/) (Web, iOS, Android, Flutter, Unity, etc.)

You should see the avatar's video stream and hear its voice. Speak to it — the lips will move in sync with its responses!

---

## ⚙️ Configuration Reference

### Agent Configuration (`agent_with_avatar.py`)

| Setting | Location | Default | Description |
|---------|----------|---------|-------------|
| `avatar_id` | Line ~545 | `"avatar_3"` | Name of the prepared avatar |
| `video_path` | Line ~546 | `"./data/images/avatar_3"` | Source video/image path |
| `fps` | Line ~547 | `30` | Output frame rate (25–30 recommended) |
| `width` / `height` | Line ~548-549 | `512` | Output resolution |
| STT model | Line ~564 | `"gpt-4o-transcribe"` | OpenAI transcription model |
| TTS model | Line ~569 | `"gpt-4o-mini-tts"` | OpenAI text-to-speech model |
| TTS voice | Line ~570 | `"ash"` | Voice: ash, ballad, coral, sage, verse, alloy, echo, fable, onyx, nova, shimmer |
| LLM model | Line ~584 | `"gpt-4o-mini"` | OpenAI chat model |
| Agent prompt | Line ~504-509 | Friendly assistant | System instructions for the LLM |

### Avatar Engine (`musetalk_livekit/avatar.py`)

| Setting | Default | Description |
|---------|---------|-------------|
| `batch_size` | `4` | Inference batch size (lower = less VRAM) |
| `buffer_size` | `8000` | Audio buffer in samples (0.5s at 16kHz) |
| `min_buffer_size` | `8000` | Minimum samples before Whisper processing |
| `frame_queue` maxsize | `30` | Maximum queued lip-sync frames |
| `audio_queue` maxsize | `100` | Maximum queued audio chunks |

---

## 📊 Performance

**Benchmarked on NVIDIA RTX 3090 (24GB VRAM):**

| Metric | Value |
|--------|-------|
| Avatar load time | 8–12 seconds |
| Lip-sync latency | < 50 ms |
| Frame generation | 25–30 FPS |
| VRAM usage (models) | 6–8 GB |
| VRAM usage (inference) | 2–4 GB |
| Audio buffer | 0.5 seconds |
| Whisper processing | 15–20 ms per chunk |

---

## 🔧 Troubleshooting

<details>
<summary><b>CUDA out of memory</b></summary>

```bash
# Check what's using the GPU
nvidia-smi

# Kill stale processes
sudo fuser -v /dev/nvidia*

# Reduce batch size in musetalk_livekit/avatar.py:
self.batch_size = 2  # default is 4
```
</details>

<details>
<summary><b>"Avatar materials not found"</b></summary>

```bash
# Check if avatar is prepared
ls ./results/v15/avatars/

# Prepare it if missing
python prepare_avatar.py --avatar my_avatar --video ./data/video/video.mp4

# Make sure avatar_id in agent_with_avatar.py matches exactly
```
</details>

<details>
<summary><b>"config.json not found in models/sd-vae"</b></summary>

```bash
cd models
rm -rf sd-vae              # Remove broken link
ln -s sd-vae-ft-mse sd-vae # Create correct symlink
cd ..
```
</details>

<details>
<summary><b>huggingface-hub version conflict</b></summary>

```bash
pip install "huggingface-hub>=0.28.1,<1.0"
pip install transformers>=4.40.0
```
</details>

<details>
<summary><b>No lip movement at all</b></summary>

Check the agent logs for these indicators:
- `✅ "Processing X samples for lip-sync..."` — audio is reaching the avatar
- `✅ "Whisper features extracted"` — audio features are being computed
- `✅ "Generated lip-sync frame #X"` — frames are being produced

If missing, verify:
1. The avatar loaded before TTS started
2. Audio buffer size ≥ 8000 samples
3. `avatar.add_audio()` is being called from the TTS wrapper
</details>

<details>
<summary><b>Poor lip-sync quality</b></summary>

- **Re-prepare the avatar** with a higher-quality source video/image
- Ensure source has clear frontal face, good lighting, 512×512+ resolution
- Try using a video source instead of a single image (more natural movement)
</details>

For comprehensive troubleshooting, see **[TROUBLESHOOTING_CHECKLIST.md](./TROUBLESHOOTING_CHECKLIST.md)**.

---

## 🧩 How the Integration Works

### Core Components

| Component | Role | Key File |
|-----------|------|----------|
| **`MuseTalkAvatar`** | Loads MuseTalk models (VAE, UNet, Whisper, PE), processes audio → generates lip-synced frames | [`musetalk_livekit/avatar.py`](./musetalk_livekit/avatar.py) |
| **`AvatarSession`** | Manages the LiveKit video track — publishes frames from the avatar at the target FPS | [`musetalk_livekit/session.py`](./musetalk_livekit/session.py) |
| **`TTSWithLatentDiffusionLipSync`** | Wraps OpenAI TTS to intercept audio → sends it to the avatar for lip-sync while streaming audio to the user | [`agent_with_avatar.py`](./agent_with_avatar.py) |
| **`TTSStreamWrapper`** | Real-time wrapper that processes each TTS audio chunk immediately as it arrives | [`agent_with_avatar.py`](./agent_with_avatar.py) |
| **`AvatarAssistant`** | LiveKit `Agent` subclass with customizable system prompt | [`agent_with_avatar.py`](./agent_with_avatar.py) |

### Startup Sequence

The agent initializes in a strict order to ensure the avatar is visible before the first interaction:

```
1️⃣  Connect to LiveKit Room
2️⃣  Clear GPU Memory
3️⃣  Load MuseTalk Models (VAE, UNet, Whisper, PE) → ~8-12s
4️⃣  Load Avatar Materials (latents, coords, masks, frames)
5️⃣  Create & Publish Video Track to LiveKit Room
6️⃣  Start Avatar Frame Loop (idle frame displayed)
7️⃣  Initialize STT (gpt-4o-transcribe)
8️⃣  Initialize TTS (gpt-4o-mini-tts) + Lip-Sync Wrapper
9️⃣  Start Agent Session with VAD
🔟  Send Greeting → First lip-synced response
```

### Real-Time Audio Processing

When the agent speaks, audio flows through two parallel paths:

```
TTS Audio Stream
    │
    ├──► [Path 1] yield chunk → LiveKit audio track → user hears speech immediately
    │
    └──► [Path 2] resample 24kHz→16kHz → avatar.add_audio()
              │
              ▼
         Audio Buffer (accumulate 0.5s)
              │
              ▼
         Whisper Feature Extraction
              │
              ▼
         UNet Latent Diffusion (single-step)
              │
              ▼
         VAE Decode → Blend → Frame Queue
              │
              ▼
         AvatarSession._generate_video_frames() polls queue
              │
              ▼
         LiveKit video track → user sees lip-synced avatar
```

---

## 🎓 Training Your Own MuseTalk Model

This project includes MuseTalk's full training pipeline if you want to train on your own dataset.

### Data Preparation

```bash
# Place source videos in dataset folder
# e.g., ./dataset/HDTF/source/

# Run preprocessing
python -m scripts.preprocess --config ./configs/training/preprocess.yaml
```

### Two-Stage Training

```bash
# Stage 1: Base model training
sh train.sh stage1

# Stage 2: Fine-tuning with temporal consistency
sh train.sh stage2
```

### GPU Memory Requirements

| Stage | Batch Size | Grad. Accum. | VRAM/GPU | 
|-------|-----------|--------------|----------|
| Stage 1 | 32 | 1 | ~74 GB |
| Stage 2 | 2 | 8 | ~85 GB |

See [`configs/training/`](./configs/training/) for detailed configuration options.

---

## 📚 Additional Documentation

| Document | Description |
|----------|-------------|
| [SETUP_GUIDE.md](./SETUP_GUIDE.md) | Comprehensive installation and configuration guide |
| [QUICK_REFERENCE.md](./QUICK_REFERENCE.md) | Printable quick-reference command card |
| [TROUBLESHOOTING_CHECKLIST.md](./TROUBLESHOOTING_CHECKLIST.md) | Step-by-step debugging checklist |

---

## 🙏 Acknowledgements

This project builds on the work of several open-source projects:

- **[MuseTalk](https://github.com/TMElyralab/MuseTalk)** by Lyra Lab, Tencent Music Entertainment — the core lip-sync model
- **[LiveKit](https://livekit.io/)** — real-time audio/video infrastructure
- **[OpenAI](https://platform.openai.com/)** — STT, TTS, and LLM APIs
- **[Whisper](https://github.com/openai/whisper)** — audio feature extraction
- **[Stable Diffusion VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse)** — image encoder/decoder
- **[DWPose](https://github.com/IDEA-Research/DWPose)**, **[S3FD](https://github.com/yxlijun/S3FD.pytorch)**, **[face-parsing](https://github.com/zllrunning/face-parsing.PyTorch)** — face detection and parsing
- **[LatentSync](https://huggingface.co/ByteDance/LatentSync)** — SyncNet for training

---

## 📄 Citation

If you use MuseTalk in your research, please cite the original paper:

```bibtex
@article{musetalk,
  title={MuseTalk: Real-Time High-Fidelity Video Dubbing via Spatio-Temporal Sampling},
  author={Zhang, Yue and Zhong, Zhizhou and Liu, Minhao and Chen, Zhaokang and Wu, Bin and Zeng, Yubin and Zhan, Chao and He, Yingjie and Huang, Junxin and Zhou, Wenjiang},
  journal={arXiv preprint arXiv:2410.10122},
  year={2025}
}
```

---

## ⚖️ License

- **Code:** Released under the [MIT License](./LICENSE) — no restrictions for academic or commercial use.
- **MuseTalk Model Weights:** Available for any purpose, including commercial.
- **Third-Party Models:** Must comply with their respective licenses (Whisper, VAE, DWPose, S3FD, etc.).
- **Test Data:** Collected from the internet — available for non-commercial research only.

---

## ⚠️ Disclaimer

This project is intended to positively impact AI-driven avatar generation. Users are free to create avatars using this tool but are expected to **comply with local laws** and **use it responsibly**. The developers assume no responsibility for potential misuse.

---

<p align="center">
  <b>Built with ❤️ for natural avatar conversations</b>
</p>
