# MuseTalk LiveKit - Quick Reference Card

## 🚀 Essential Commands

### Setup (One-Time)
```bash
# 1. Create environment
python3.10 -m venv venv && source venv/bin/activate

# 2. Install packages
pip install -r requirements.txt

# 3. Download models
./download_weights.sh

# 4. Create symlink
cd models && ln -s sd-vae-ft-mse sd-vae && cd ..
```

### Prepare Avatar (Required Before First Run)

**From Video (Recommended):**
```bash
python prepare_avatar.py \
  --avatar my_avatar \
  --video ./data/video/your_video.mp4
```

**From Image:**
```bash
mkdir -p ./data/images/my_avatar
cp avatar.png ./data/images/my_avatar/
python prepare_avatar.py \
  --avatar my_avatar \
  --video ./data/images/my_avatar \
  --image
```

### Run Agent
```bash
# Development mode (verbose logs)
python agent_with_avatar.py dev

# Production mode
python agent_with_avatar.py start
```

---

## 🔍 Verification Commands

### Check Models
```bash
# Verify models downloaded
ls -la ./models/sd-vae-ft-mse/diffusion_pytorch_model.bin
ls -la ./models/musetalk/pytorch_model.bin
ls -la ./models/whisper/pytorch_model.bin

# Check symlink
ls -l ./models/sd-vae
# Should show: sd-vae -> sd-vae-ft-mse
```

### Check Avatar Materials
```bash
# List prepared avatars
ls ./results/v15/avatars/

# Check specific avatar
ls -la ./results/v15/avatars/my_avatar/
# Should have: full_imgs/, mask/, latents.pt, coords.pkl, mask_coords.pkl
```

### GPU Status
```bash
# Check GPU usage
nvidia-smi

# Kill GPU processes
sudo fuser -v /dev/nvidia* | grep python
sudo kill -9 <PID>
```

---

## ⚙️ Configuration Checklist

### `.env.local` (Required)
```bash
LIVEKIT_URL=wss://your-server.livekit.cloud
LIVEKIT_API_KEY=your_key
LIVEKIT_API_SECRET=your_secret
OPENAI_API_KEY=sk-your-key
```

### `agent_with_avatar.py` (Line 545)
```python
avatar_id="my_avatar",  # ← Must match prepared avatar name!
```

---

## 🐛 Quick Fixes

### CUDA Out of Memory
```bash
# Clear cache
python -c "import torch; torch.cuda.empty_cache()"

# Or restart
sudo service nvidia-persistenced restart
```

### Version Conflicts
```bash
pip install "huggingface-hub>=0.28.1,<1.0"
```

### Broken Symlink
```bash
cd models
rm -rf sd-vae
ln -s sd-vae-ft-mse sd-vae
cd ..
```

### Avatar Not Found
```bash
# Prepare it first!
python prepare_avatar.py --avatar my_avatar --video ./data/video/video.mp4

# Then update agent_with_avatar.py line 545
```

---

## 📊 Expected Logs

### ✅ Successful Startup
```
🎮 GPU: NVIDIA GeForce RTX 3090
💾 VRAM: 24.00GB total
🎭 [1/4] Loading Avatar FIRST...
✅ Loading avatar materials from ./results/v15/avatars/my_avatar
✅ Loaded 250 frames
✅ Loaded 250 latents
✅ [1/4] Avatar loaded and visible!
🎙️ [2/4] Setting up STT...
✅ [2/4] STT Ready!
🔊 [3/4] Setting up TTS...
✅ [3/4] TTS Ready with real-time lip-sync!
🤖 [4/4] Starting agent session...
✅ [4/4] Agent session started!
🎉 ALL SYSTEMS READY!
```

### ✅ During Conversation
```
🎵 Processing 8000 samples (0.50s) for lip-sync...
✅ Whisper features extracted (length: 15)
✅ Generated lip-sync frame #1
✅ Generated lip-sync frame #2
✅ Generated lip-sync frame #3
```

### ❌ Common Errors

**Error:** `Avatar materials not found`
**Fix:** Run `python prepare_avatar.py` first

**Error:** `CUDA out of memory`
**Fix:** Clear GPU with `nvidia-smi` and kill processes

**Error:** `config.json not found in models/sd-vae`
**Fix:** Create symlink: `cd models && ln -s sd-vae-ft-mse sd-vae`

**Error:** `huggingface-hub version conflict`
**Fix:** `pip install "huggingface-hub>=0.28.1,<1.0"`

---

## 🎯 File Locations

| Item | Path |
|------|------|
| Agent code | `agent_with_avatar.py` |
| Preparation script | `prepare_avatar.py` |
| Models | `./models/` |
| Source videos | `./data/video/` |
| Source images | `./data/images/` |
| Prepared avatars | `./results/v15/avatars/` |
| Environment vars | `.env.local` |

---

## 📞 Help

**Detailed docs:** [SETUP_GUIDE.md](./SETUP_GUIDE.md)
**Troubleshooting:** [SETUP_GUIDE.md#troubleshooting](./SETUP_GUIDE.md#troubleshooting)

---

**Print this page for quick reference!** 📄
