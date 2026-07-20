#!/usr/bin/env python3
"""
Script to prepare avatar materials for MuseTalk
This needs to be run before using the avatar in the agent
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

def check_models():
    """Check if required models are downloaded"""
    model_paths = [
        "./models/musetalk/pytorch_model.bin",
        "./models/whisper",
        "./models/sd-vae-ft-mse"
    ]
    
    for path in model_paths:
        if not os.path.exists(path):
            print(f"❌ Model not found: {path}")
            print("Please run: ./download_weights.sh")
            return False
    
    print("✅ All models found")
    return True

def prepare_avatar(avatar_name="musk", video_path="./assets/demo/musk", is_image=False):
    """Prepare avatar materials using the realtime inference script"""
    
    # Check if avatar already exists
    avatar_path = f"./results/v15/avatars/{avatar_name}"
    if os.path.exists(avatar_path):
        print(f"✅ Avatar '{avatar_name}' already prepared at {avatar_path}")
        return True
    
    print(f"Preparing avatar '{avatar_name}' from {video_path}...")
    
    # Create config file for preparation
    # For single images, video_path should point to a folder with the image
    config_content = f"""
{avatar_name}:
  video_path: {video_path}
  preparation: true
  audio_clips:
    test: ./data/audio/eng.wav
"""
    
    config_path = f"./configs/inference/avatar_{avatar_name}.yaml"
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    # Run preparation using the realtime inference script
    cmd = [
        sys.executable,
        "./scripts/realtime_inference.py",
        "--inference_config", config_path,
        "--version", "v15",
        "--batch_size", "4",
        "--skip_save_images"
    ]
    
    print(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        print(f"✅ Avatar '{avatar_name}' prepared successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to prepare avatar: {e}")
        print(f"Error output: {e.stderr}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Prepare MuseTalk avatar for LiveKit integration")
    parser.add_argument("--avatar", default="musk", help="Avatar name (default: musk)")
    parser.add_argument("--video", default="./assets/demo/musk", help="Path to video or image folder")
    parser.add_argument("--image", action="store_true", help="Prepare from single image instead of video")
    args = parser.parse_args()
    
    print("🎭 MuseTalk Avatar Preparation")
    print("=" * 50)
    
    # Check models first
    if not check_models():
        print("\n⚠️  Please download the models first:")
        print("   Run: ./download_weights.sh")
        sys.exit(1)
    
    # Prepare avatar
    if prepare_avatar(args.avatar, args.video, args.image):
        print("\n✅ Avatar preparation complete!")
        print(f"You can now run: python agent_with_avatar.py")
    else:
        print("\n❌ Avatar preparation failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
