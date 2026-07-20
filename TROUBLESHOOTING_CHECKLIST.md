# MuseTalk LiveKit - Troubleshooting Checklist

Use this checklist to diagnose and fix common issues.

---

## 🔍 Pre-Flight Checklist

Before running the agent, verify:

### ✅ Models Downloaded
```bash
□ VAE model exists
  ls ./models/sd-vae-ft-mse/diffusion_pytorch_model.bin

□ MuseTalk UNet exists
  ls ./models/musetalk/pytorch_model.bin

□ Whisper model exists
  ls ./models/whisper/pytorch_model.bin

□ Symlink created
  ls -l ./models/sd-vae
  # Should show: sd-vae -> sd-vae-ft-mse
```

**Fix if missing:**
```bash
./download_weights.sh
cd models && ln -s sd-vae-ft-mse sd-vae && cd ..
```

### ✅ Avatar Prepared
```bash
□ Avatar directory exists
  ls ./results/v15/avatars/my_avatar/

□ Avatar materials present
  ls ./results/v15/avatars/my_avatar/latents.pt
  ls ./results/v15/avatars/my_avatar/coords.pkl
  ls ./results/v15/avatars/my_avatar/full_imgs/
```

**Fix if missing:**
```bash
python prepare_avatar.py --avatar my_avatar --video ./data/video/video.mp4
```

### ✅ Environment Variables
```bash
□ .env.local exists
  cat .env.local

□ All keys present
  grep LIVEKIT_URL .env.local
  grep LIVEKIT_API_KEY .env.local
  grep OPENAI_API_KEY .env.local
```

**Fix if missing:**
Create `.env.local` with required keys.

### ✅ Agent Configuration
```bash
□ Avatar ID matches prepared avatar
  grep "avatar_id=" agent_with_avatar.py
  # Should match: ./results/v15/avatars/<avatar_id>/
```

**Fix if mismatch:**
Edit `agent_with_avatar.py` line 545 to match prepared avatar name.

---

## 🐛 Common Issues & Solutions

### Issue 1: CUDA Out of Memory

**Symptoms:**
```
RuntimeError: CUDA out of memory
```

**Diagnosis:**
```bash
# Check GPU usage
nvidia-smi

# Look for other Python processes using GPU
ps aux | grep python
```

**Solutions:**
```bash
# Solution 1: Clear GPU cache
python -c "import torch; torch.cuda.empty_cache()"

# Solution 2: Kill other GPU processes
sudo fuser -v /dev/nvidia* | grep python
sudo kill -9 <PID>

# Solution 3: Restart NVIDIA services
sudo service nvidia-persistenced restart

# Solution 4: Reduce batch size (in musetalk_livekit/avatar.py)
# Line 59: self.batch_size = 2  (default is 4)
```

---

### Issue 2: Avatar Materials Not Found

**Symptoms:**
```
ERROR: Avatar materials not found at ./results/v15/avatars/my_avatar
WARNING: Please run the preparation script first
```

**Diagnosis:**
```bash
# Check if avatar exists
ls ./results/v15/avatars/

# Check avatar ID in agent code
grep "avatar_id=" agent_with_avatar.py
```

**Solutions:**
```bash
# Solution 1: Prepare avatar
python prepare_avatar.py --avatar my_avatar --video ./data/video/video.mp4

# Solution 2: Fix avatar_id in agent_with_avatar.py
# Edit line 545 to match the prepared avatar name

# Solution 3: Check for typos (avatar_3 vs avator_3)
ls ./results/v15/avatars/ | grep -i avatar
```

---

### Issue 3: Config.json Not Found

**Symptoms:**
```
OSError: Error no file named config.json found in directory models/sd-vae.
```

**Diagnosis:**
```bash
# Check if symlink exists and is valid
ls -l ./models/sd-vae

# Check if actual model exists
ls ./models/sd-vae-ft-mse/config.json
```

**Solutions:**
```bash
# Remove broken symlink and recreate
cd models
rm -rf sd-vae
ln -s sd-vae-ft-mse sd-vae
cd ..

# Verify symlink works
cat ./models/sd-vae/config.json
```

---

### Issue 4: Huggingface Version Conflict

**Symptoms:**
```
ImportError: huggingface-hub>=0.19.3,<1.0 is required
but found huggingface-hub==1.1.2
```

**Diagnosis:**
```bash
# Check installed version
pip list | grep huggingface-hub
```

**Solutions:**
```bash
# Install compatible version (satisfies all requirements)
pip install "huggingface-hub>=0.28.1,<1.0"

# Or specific version
pip install huggingface-hub==0.28.1

# Verify no conflicts
pip check
```

---

### Issue 5: No Lip Movement

**Symptoms:**
- Avatar video shows but lips don't move
- Audio plays correctly
- No "Generated lip-sync frame" logs

**Diagnosis:**
```bash
# Check logs for:
□ "Loading avatar materials" - Should show loaded frames/latents
□ "Processing X samples for lip-sync" - Should appear during speech
□ "Whisper features extracted" - Should appear for each chunk
□ "Generated lip-sync frame #X" - Should increment during speech
```

**Solutions:**

**If no "Processing" logs:**
```python
# Check audio buffer size in musetalk_livekit/avatar.py
# Lines 94-97, should be:
self.buffer_size = 8000       # 0.5 seconds minimum
self.min_buffer_size = 8000   # Must match
```

**If "Processing" but no "Whisper features":**
```python
# Audio chunks too short for Whisper
# Increase buffer size in musetalk_livekit/avatar.py
self.buffer_size = 16000  # Try 1 second
```

**If no materials loaded:**
```bash
# Avatar not prepared correctly
python prepare_avatar.py --avatar my_avatar --video ./data/video/video.mp4
```

---

### Issue 6: Poor Lip-Sync Quality

**Symptoms:**
- Lips move but don't match speech well
- Jerky or unnatural movements

**Diagnosis:**
```bash
# Check avatar materials quality
ls -lh ./results/v15/avatars/my_avatar/latents.pt
# Should be 50MB+ (larger = more frames = better quality)

# Count frames
ls ./results/v15/avatars/my_avatar/full_imgs/ | wc -l
# Should be 100+ frames for good variation
```

**Solutions:**

**Solution 1: Use better source video**
```bash
# Requirements:
# - Clear frontal face
# - Good lighting
# - High resolution (512x512+)
# - Multiple expressions/angles
# - Duration: 5-10 seconds

python prepare_avatar.py --avatar my_avatar --video ./data/video/better_video.mp4
```

**Solution 2: Increase audio buffer**
```python
# In musetalk_livekit/avatar.py, lines 94-97
self.buffer_size = 16000  # Increase to 1 second
self.min_buffer_size = 16000
```

**Solution 3: Adjust FPS**
```python
# In agent_with_avatar.py, line 547
fps=25,  # Try 25 instead of 30 for smoother transitions
```

---

### Issue 7: Avatar Preparation Failed

**Symptoms:**
```
❌ Failed to prepare avatar
Command returned non-zero exit status 1
```

**Diagnosis:**
```bash
# Run preparation directly to see full error
python ./scripts/realtime_inference.py \
  --inference_config ./configs/inference/avatar_my_avatar.yaml \
  --version v15 \
  --batch_size 4 \
  --skip_save_images
```

**Common Causes & Solutions:**

**Face not detected:**
```bash
# Ensure image/video has clear frontal face
# Try different video/image
# Check if face landmarks are visible
```

**GPU out of memory during preparation:**
```bash
# Reduce batch size
python prepare_avatar.py --avatar my_avatar --video ./data/video/video.mp4
# Then edit the generated config to use --batch_size 2
```

**Video format not supported:**
```bash
# Convert video to MP4
ffmpeg -i input.avi -c:v libx264 output.mp4
python prepare_avatar.py --avatar my_avatar --video output.mp4
```

---

### Issue 8: Agent Starts But No Video Stream

**Symptoms:**
- Agent logs show "Avatar loaded"
- No video appears in LiveKit room

**Diagnosis:**
```bash
# Check logs for:
□ "Avatar loaded and visible! Video track published to LiveKit"
□ "Video source ready"
□ No errors in LiveKit connection
```

**Solutions:**
```bash
# Solution 1: Check LiveKit credentials
cat .env.local | grep LIVEKIT

# Solution 2: Verify avatar has frames
ls ./results/v15/avatars/my_avatar/full_imgs/ | wc -l
# Should be > 0

# Solution 3: Check GPU memory
nvidia-smi
# Ensure enough VRAM for inference

# Solution 4: Restart agent
# Sometimes first connection needs retry
```

---

## 📊 Health Check Script

Create and run this to verify everything:

```bash
#!/bin/bash
# save as: check_health.sh

echo "🔍 MuseTalk Health Check"
echo "========================"

# Check Python
echo -n "Python 3.10: "
python --version 2>&1 | grep -q "3.10" && echo "✅" || echo "❌"

# Check CUDA
echo -n "CUDA available: "
python -c "import torch; print('✅' if torch.cuda.is_available() else '❌')"

# Check models
echo -n "VAE model: "
[ -f "./models/sd-vae-ft-mse/diffusion_pytorch_model.bin" ] && echo "✅" || echo "❌"
echo -n "UNet model: "
[ -f "./models/musetalk/pytorch_model.bin" ] && echo "✅" || echo "❌"
echo -n "Whisper model: "
[ -f "./models/whisper/pytorch_model.bin" ] && echo "✅" || echo "❌"
echo -n "Symlink: "
[ -L "./models/sd-vae" ] && echo "✅" || echo "❌"

# Check environment
echo -n ".env.local: "
[ -f ".env.local" ] && echo "✅" || echo "❌"

# Check avatar
AVATAR_ID=$(grep "avatar_id=" agent_with_avatar.py | head -1 | cut -d'"' -f2)
echo -n "Avatar ($AVATAR_ID): "
[ -d "./results/v15/avatars/$AVATAR_ID" ] && echo "✅" || echo "❌"
echo -n "Avatar materials: "
[ -f "./results/v15/avatars/$AVATAR_ID/latents.pt" ] && echo "✅" || echo "❌"

echo "========================"
echo "Health check complete!"
```

**Run:**
```bash
chmod +x check_health.sh
./check_health.sh
```

---

## 📞 Still Having Issues?

1. **Check logs carefully** - Error messages often contain the solution
2. **Review [SETUP_GUIDE.md](./SETUP_GUIDE.md)** - Full documentation
3. **Try Quick Reference** - [QUICK_REFERENCE.md](./QUICK_REFERENCE.md)
4. **Open GitHub Issue** - Include logs and system info

**System Info to Include:**
```bash
python --version
nvidia-smi
pip list | grep -E "torch|livekit|transformers|diffusers|huggingface"
ls ./results/v15/avatars/
ls ./models/
```

---

**Remember:** 90% of issues are from:
- ❌ Models not downloaded
- ❌ Avatar not prepared
- ❌ Wrong avatar_id in config
- ❌ Missing symlink
- ❌ GPU memory full

Check these first! ✅
