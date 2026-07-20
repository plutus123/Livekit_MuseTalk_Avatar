# MuseTalk LiveKit Real-Time Avatar

Real-time lip-sync avatar powered by MuseTalk + LiveKit + OpenAI.

![Status](https://img.shields.io/badge/status-production-green)
![Python](https://img.shields.io/badge/python-3.10-blue)
![CUDA](https://img.shields.io/badge/cuda-11.7%2B-green)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Models

```bash
./download_weights.sh

# Create required symlink
cd models && ln -s sd-vae-ft-mse sd-vae && cd ..
```

### 3. Setup Environment

Create `.env.local`:
```bash
LIVEKIT_URL=wss://your-server.livekit.cloud
LIVEKIT_API_KEY=your_key
LIVEKIT_API_SECRET=your_secret
OPENAI_API_KEY=sk-your-openai-key
```

### 4. Prepare Avatar

**From Video:**
```bash
python prepare_avatar.py --avatar my_avatar --video ./data/video/video.mp4
```

**From Image:**
```bash
mkdir -p ./data/images/my_avatar
cp avatar.png ./data/images/my_avatar/
python prepare_avatar.py --avatar my_avatar --video ./data/images/my_avatar --image
```

### 5. Update Agent Config

Edit `agent_with_avatar.py` line 545:
```python
avatar_id="my_avatar",  # Change to your avatar name
```

### 6. Run Agent

```bash
python agent_with_avatar.py dev
```

---

## 📖 Full Documentation

See **[SETUP_GUIDE.md](./SETUP_GUIDE.md)** for:
- Detailed installation instructions
- Avatar preparation guide
- Configuration options
- Troubleshooting
- Architecture details

---

## ✨ Features

- ✅ **Real-time lip-sync** with <50ms latency
- ✅ **OpenAI Integration** for STT/TTS/LLM
- ✅ **GPU Accelerated** CUDA inference
- ✅ **Natural Conversations** with VAD
- ✅ **Flexible Avatar Sources** (video or images)

---

## 🎯 Requirements

- **GPU:** NVIDIA with 8GB+ VRAM
- **Python:** 3.10
- **CUDA:** 11.7+
- **Models:** ~4GB (auto-downloaded)

---

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| CUDA OOM | Clear GPU: `nvidia-smi` → kill processes |
| Avatar not found | Run `python prepare_avatar.py` first |
| No lip-sync | Check logs for "Generated lip-sync frame" |
| Version conflicts | `pip install "huggingface-hub>=0.28.1,<1.0"` |

Full troubleshooting: [SETUP_GUIDE.md#troubleshooting](./SETUP_GUIDE.md#troubleshooting)

---

## 📊 Architecture

```
Speech → OpenAI STT → LLM → TTS → [Audio + Lip-Sync] → LiveKit
                                        ↓              ↓
                                   Avatar Frames   Audio Stream
```

**Lip-Sync Pipeline:**
```
Audio → Whisper Features → UNet + VAE → Blending → Frames
```

---

## 📝 Project Structure

```
MuseTalk/
├── agent_with_avatar.py       # Main agent
├── prepare_avatar.py          # Avatar preparation
├── musetalk_livekit/          # LiveKit integration
│   ├── avatar.py              # MuseTalk core
│   └── session.py             # Video streaming
├── models/                    # Pre-trained models (4GB)
├── data/
│   ├── video/                 # Source videos
│   └── images/                # Source images
└── results/v15/avatars/       # Prepared avatars
    └── my_avatar/
        ├── full_imgs/         # Frames
        ├── mask/              # Masks
        ├── latents.pt         # Latents
        └── coords.pkl         # Coordinates
```

---

## 🎓 Credits

- **MuseTalk:** [TMElyralab/MuseTalk](https://github.com/TMElyralab/MuseTalk)
- **LiveKit:** [livekit.io](https://livekit.io/)
- **OpenAI:** [platform.openai.com](https://platform.openai.com/)

---

## 📞 Support

**Issues?** Check [SETUP_GUIDE.md](./SETUP_GUIDE.md) or open a GitHub issue.

**Need Help?** Review logs for error messages and refer to troubleshooting section.

---

**Built with ❤️ for natural avatar conversations** 🎭✨
