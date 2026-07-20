"""
MuseTalk Avatar implementation for real-time video generation
"""

import torch
import cv2
import numpy as np
import asyncio
import time
import threading
import queue
from typing import Optional, Dict, Any
import os
import pickle
import copy
import glob
import json
from transformers import WhisperModel
import logging
import io
from PIL import Image

# Lazy imports to avoid blocking at module level
# These will be imported when needed in methods

logger = logging.getLogger(__name__)

class MuseTalkAvatar:
    """
    MuseTalk Avatar for generating real-time talking head videos
    """
    
    def __init__(
        self,
        avatar_id: str,
        video_path: str,
        device: str = "cuda:0",
        fps: int = 25,
        batch_size: int = 4,
        version: str = "v15",
        model_dir: str = "./models",
        **kwargs
    ):
        """
        Initialize MuseTalk Avatar
        
        Args:
            avatar_id: Unique identifier for the avatar
            video_path: Path to the reference video or image folder
            device: Device to run inference on
            fps: Frames per second for output video
            batch_size: Batch size for inference
            version: MuseTalk version (v1 or v15)
            model_dir: Directory containing MuseTalk models
        """
        self.avatar_id = avatar_id
        self.video_path = video_path
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.fps = fps
        self.batch_size = batch_size
        self.version = version
        self.model_dir = model_dir
        
        # Set paths
        if version == "v15":
            self.base_path = f"./results/{version}/avatars/{avatar_id}"
        else:
            self.base_path = f"./results/avatars/{avatar_id}"
            
        self.avatar_path = self.base_path
        self.full_imgs_path = f"{self.avatar_path}/full_imgs"
        self.coords_path = f"{self.avatar_path}/coords.pkl"
        self.latents_out_path = f"{self.avatar_path}/latents.pt"
        self.mask_out_path = f"{self.avatar_path}/mask"
        self.mask_coords_path = f"{self.avatar_path}/mask_coords.pkl"
        self.avatar_info_path = f"{self.avatar_path}/avatar_info.json"
        
        # Initialize models
        self._init_models()
        
        # Load or prepare avatar materials
        import asyncio
        # Run loading in a way that doesn't block
        self.loading_complete = False
        asyncio.create_task(self._async_load_wrapper())
        
        # Real-time processing
        self.is_processing = False
        self.audio_queue = queue.Queue(maxsize=100)
        self.frame_queue = queue.Queue(maxsize=30)
        self.current_frame_idx = 0
        
        # Audio buffering optimized for real-time lip-sync
        self.audio_buffer = []
        self.buffer_size = 8000  # 0.5 seconds at 16kHz - minimum for Whisper features
        self.target_sample_rate = 16000
        self.min_buffer_size = 8000  # Minimum 0.5s - Whisper needs this much audio!
        
        logger.info(f"MuseTalk Avatar initialized: {avatar_id}")
    
    def _init_models(self):
        """Initialize MuseTalk models"""
        logger.info("Loading MuseTalk models...")
        
        # Import here to avoid blocking at module level
        from musetalk.utils.utils import load_all_model
        from musetalk.utils.face_parsing import FaceParsing
        from musetalk.utils.audio_processor import AudioProcessor
        
        # Clear GPU cache to prevent OOM errors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            logger.info(f"GPU memory cleared. Free: {torch.cuda.mem_get_info()[0] / 1024**3:.2f}GB")
        
        # Load main models
        self.vae, self.unet, self.pe = load_all_model(
            unet_model_path=f"{self.model_dir}/musetalk/pytorch_model.bin",
            vae_type="sd-vae-ft-mse",
            unet_config=f"{self.model_dir}/musetalk/musetalk.json",
            device=self.device
        )
        
        self.timesteps = torch.tensor([0], device=self.device)
        
        # Convert to half precision
        self.pe = self.pe.half().to(self.device)
        self.vae.vae = self.vae.vae.half().to(self.device)
        self.unet.model = self.unet.model.half().to(self.device)
        
        # Initialize audio processor
        self.audio_processor = AudioProcessor(feature_extractor_path=f"{self.model_dir}/whisper")
        self.weight_dtype = self.unet.model.dtype
        
        # Load Whisper model
        self.whisper = WhisperModel.from_pretrained(f"{self.model_dir}/whisper")
        self.whisper = self.whisper.to(device=self.device, dtype=self.weight_dtype).eval()
        self.whisper.requires_grad_(False)
        
        # Initialize face parser
        if self.version == "v15":
            self.fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)
        else:
            self.fp = FaceParsing()
        
        logger.info("Models loaded successfully")
    
    async def _async_load_wrapper(self):
        """Async wrapper to load materials without blocking"""
        try:
            await asyncio.get_event_loop().run_in_executor(None, self._load_avatar_materials)
            self.loading_complete = True
            logger.info("Avatar materials loaded successfully")
        except Exception as e:
            logger.error(f"Error loading avatar materials: {e}")
            self.loading_complete = False
    
    def _load_avatar_materials(self):
        """Load or prepare avatar materials"""
        # Import here to avoid blocking at module level
        from musetalk.utils.preprocessing import read_imgs
        
        if os.path.exists(self.avatar_path):
            logger.info(f"Loading existing avatar materials from {self.avatar_path}")
            # Load pre-computed materials
            self.input_latent_list_cycle = torch.load(self.latents_out_path)
            with open(self.coords_path, 'rb') as f:
                self.coord_list_cycle = pickle.load(f)
            
            input_img_list = glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]'))
            # Sort image files, handling both numeric and non-numeric filenames
            def sort_key(x):
                basename = os.path.splitext(os.path.basename(x))[0]
                try:
                    return int(basename)
                except ValueError:
                    return float('inf')  # Put non-numeric names at the end
            input_img_list = sorted(input_img_list, key=sort_key)
            self.frame_list_cycle = read_imgs(input_img_list)
            
            with open(self.mask_coords_path, 'rb') as f:
                self.mask_coords_list_cycle = pickle.load(f)
            
            input_mask_list = glob.glob(os.path.join(self.mask_out_path, '*.[jpJP][pnPN]*[gG]'))
            input_mask_list = sorted(input_mask_list, key=sort_key)
            self.mask_list_cycle = read_imgs(input_mask_list)
        else:
            logger.warning(f"Avatar materials not found at {self.avatar_path}")
            logger.warning("Please run the preparation script first")
            # For now, we'll create a simple default avatar
            self._create_default_avatar()
    
    def _create_default_avatar(self):
        """Create a default avatar for demo purposes"""
        logger.info("Creating default avatar...")
        # This is a simplified version - in production, you'd run the full preparation
        os.makedirs(self.avatar_path, exist_ok=True)
        os.makedirs(self.full_imgs_path, exist_ok=True)
        os.makedirs(self.mask_out_path, exist_ok=True)
        
        # Create dummy data for testing
        self.frame_list_cycle = []
        self.coord_list_cycle = []
        self.input_latent_list_cycle = []
        self.mask_list_cycle = []
        self.mask_coords_list_cycle = []
        
    def process_audio_chunk(self, audio_data: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """
        Process audio chunk and generate corresponding video frame
        
        Args:
            audio_data: Audio data as numpy array
            sample_rate: Sample rate of the audio
            
        Returns:
            Generated video frame as numpy array
        """
        # Lazy import to avoid blocking at module level
        from musetalk.utils.blending import get_image_blending
        
        try:
            logger.info(f"🎵 Processing {len(audio_data)} samples ({len(audio_data)/sample_rate:.2f}s) for lip-sync...")
            
            # Convert audio to features
            try:
                whisper_input_features, librosa_length = self.audio_processor.get_audio_feature_from_array(
                    audio_data, 
                    sample_rate,
                    weight_dtype=self.weight_dtype
                )
                logger.info(f"✅ Whisper features extracted (length: {librosa_length})")
            except ValueError as e:
                logger.error(f"❌ Error extracting Whisper features: {e}")
                logger.error(f"   Audio length: {len(audio_data)} samples = {len(audio_data)/sample_rate:.2f}s")
                return self._get_default_frame()
            
            whisper_chunks = self.audio_processor.get_whisper_chunk(
                whisper_input_features,
                self.device,
                self.weight_dtype,
                self.whisper,
                librosa_length,
                fps=self.fps,
                audio_padding_length_left=2,
                audio_padding_length_right=2,
            )
            
            if len(whisper_chunks) == 0:
                return self._get_default_frame()
            
            # Get corresponding latent and coordinate
            idx = self.current_frame_idx % len(self.input_latent_list_cycle)
            latent = self.input_latent_list_cycle[idx].to(device=self.device, dtype=self.unet.model.dtype)
            
            # Ensure latent is 4D [batch, channels, height, width]
            while len(latent.shape) > 4:  # Remove extra dimensions
                latent = latent.squeeze(0)
            
            if len(latent.shape) == 3:  # [channels, height, width] -> [1, channels, height, width]
                latent = latent.unsqueeze(0)
            
            # Verify we have exactly 4 dimensions
            if len(latent.shape) != 4:
                logger.error(f"Unexpected latent shape: {latent.shape}, expected 4D")
                return self._get_default_frame()
            
            whisper_feature = whisper_chunks[0].to(self.device)
            
            # Ensure correct tensor dimensions for whisper feature
            # PositionalEncoding expects [batch, seq_len, d_model] - 3D tensor
            if len(whisper_feature.shape) == 2:  # [seq_len, d_model] -> [1, seq_len, d_model]
                whisper_feature = whisper_feature.unsqueeze(0)
            elif len(whisper_feature.shape) == 4:  # [1, seq_len, d_model, extra] -> [1, seq_len, d_model]
                whisper_feature = whisper_feature.squeeze(-1)
            elif len(whisper_feature.shape) == 5:  # [1, 1, seq_len, d_model, extra] -> [1, seq_len, d_model]
                whisper_feature = whisper_feature.squeeze(1).squeeze(-1)
            
            # Ensure we have exactly 3 dimensions
            if len(whisper_feature.shape) != 3:
                logger.error(f"Unexpected whisper_feature shape: {whisper_feature.shape}")
                return self._get_default_frame()
            
            # Generate frame using UNet
            with torch.no_grad():
                audio_feature = self.pe(whisper_feature)
                pred_latents = self.unet.model(
                    latent,
                    self.timesteps,
                    encoder_hidden_states=audio_feature
                ).sample
                
                pred_latents = pred_latents.to(device=self.device, dtype=self.vae.vae.dtype)
                recon = self.vae.decode_latents(pred_latents)
                
                # Get the generated frame
                if len(recon) > 0:
                    res_frame = recon[0]
                    
                    # Blend with original frame
                    bbox = self.coord_list_cycle[idx]
                    ori_frame = copy.deepcopy(self.frame_list_cycle[idx])
                    x1, y1, x2, y2 = bbox
                    
                    # Resize generated frame to match bbox
                    res_frame_resized = cv2.resize(res_frame.astype(np.uint8), (x2 - x1, y2 - y1))
                    
                    # Get mask and blend
                    mask = self.mask_list_cycle[idx]
                    mask_crop_box = self.mask_coords_list_cycle[idx]
                    
                    final_frame = get_image_blending(
                        ori_frame,
                        res_frame_resized,
                        bbox,
                        mask,
                        mask_crop_box
                    )
                    
                    self.current_frame_idx += 1
                    logger.info(f"✅ Generated lip-sync frame #{self.current_frame_idx}")
                    return final_frame
                    
        except Exception as e:
            logger.error(f"Error processing audio chunk: {e}", exc_info=True)
            return self._get_default_frame()
    
    def _get_default_frame(self):
        """Get a default frame when no processing is available"""
        # Always return the FIRST frame (neutral/idle pose) when no audio
        # This prevents random lip movement
        if len(self.frame_list_cycle) > 0:
            return self.frame_list_cycle[0]  # Always return first frame (idle)
        else:
            # Return a blank frame
            return np.zeros((512, 512, 3), dtype=np.uint8)
    
    def start_processing(self):
        """Start the real-time processing thread"""
        if not self.is_processing:
            self.is_processing = True
            self.processing_thread = threading.Thread(target=self._processing_loop)
            self.processing_thread.start()
            logger.info("Started MuseTalk processing thread")
    
    def stop_processing(self):
        """Stop the real-time processing thread"""
        self.is_processing = False
        if hasattr(self, 'processing_thread'):
            self.processing_thread.join(timeout=5)
        logger.info("Stopped MuseTalk processing thread")
    
    def _processing_loop(self):
        
        while self.is_processing:
            try:
                # Get audio from queue
                if not self.audio_queue.empty():
                    audio_chunk = self.audio_queue.get(timeout=0.1)
                    
                    # Process audio and generate frame
                    frame = self.process_audio_chunk(audio_chunk, sample_rate=16000)
                    
                    # Put frame in output queue
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()  # Remove oldest frame
                        except:
                            pass
                    self.frame_queue.put(frame)
                    logger.info(f"🎭 Generated lip-sync frame, queue size: {self.frame_queue.qsize()}")
                else:
                    # If no audio, just wait - don't generate frames
                    # The get_frame() method will return idle frame automatically
                    time.sleep(0.001)  # Very small sleep for faster response
                    
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in processing loop: {e}")
                time.sleep(0.1)
    
    def add_audio(self, audio_data: np.ndarray):
        """Add audio data to processing queue with minimal buffering for perfect sync"""
        try:
            # Add to buffer
            self.audio_buffer.extend(audio_data)
            
            # Process immediately when we have minimum audio (0.05 seconds)
            # Lower latency = better lip-sync
            if len(self.audio_buffer) >= self.min_buffer_size:
                # Process all available audio immediately
                while len(self.audio_buffer) >= self.min_buffer_size:
                    # Take a small chunk for immediate processing
                    chunk_size = min(self.buffer_size, len(self.audio_buffer))
                    buffered_audio = np.array(self.audio_buffer[:chunk_size])
                    
                    # Remove processed samples
                    self.audio_buffer = self.audio_buffer[chunk_size:]
                    
                    # Add to processing queue immediately
                    if self.audio_queue.full():
                        self.audio_queue.get_nowait()  # Remove oldest if full
                    self.audio_queue.put(buffered_audio)
                    logger.debug(f"⚡ Fast-processed {len(buffered_audio)} samples (buffer: {len(self.audio_buffer)})")  
        except Exception as e:
            logger.error(f"Error processing audio chunk: {e}")
    
    def get_frame(self) -> Optional[np.ndarray]:
        """Get the latest generated frame"""
        try:
            # Only return processed frames if queue has items
            if not self.frame_queue.empty():
                frame = self.frame_queue.get_nowait()
                logger.debug(f"📹 Returning processed frame from queue (queue size: {self.frame_queue.qsize()})")
                return frame
        except:
            pass
        
        # Return idle frame when no audio is being processed
        return self._get_default_frame()
    
    def get_frame_as_jpeg(self) -> bytes:
        """Get the latest frame as JPEG bytes"""
        frame = self.get_frame()
        if frame is not None:
            # Convert to PIL Image
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Save to bytes
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format='JPEG', quality=85)
            img_byte_arr = img_byte_arr.getvalue()
            return img_byte_arr
        return b''
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.stop_processing()
