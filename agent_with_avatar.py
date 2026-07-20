"""Voice Agent with MuseTalk Avatar Integration - Latent Diffusion Approach"""

import asyncio
import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from livekit import agents, rtc
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.plugins import (
    openai,
    noise_cancellation,
    silero,
)
import logging
import numpy as np
import torch
from typing import TYPE_CHECKING, Optional
import librosa

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv(".env.local")

# Configure PyTorch CUDA memory allocator to reduce fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

# Log GPU info at startup
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    logger.info(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"💾 VRAM: {torch.cuda.mem_get_info()[1] / 1024**3:.2f}GB total")


class TTSStreamWrapper:
    """Wrapper for TTS stream to intercept audio for lip-sync"""
    
    def __init__(self, base_stream, avatar_session_ref: dict):
        self.base_stream = base_stream
        self.avatar_session_ref = avatar_session_ref
        self.text = ""
        
    async def __aenter__(self):
        """Enter async context manager"""
        self.stream = await self.base_stream.__aenter__()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit async context manager"""
        return await self.base_stream.__aexit__(exc_type, exc_val, exc_tb)
    
    def __aiter__(self):
        """Return async iterator"""
        return self._wrap_stream()
    
    async def _wrap_stream(self):
        """
        REAL-TIME chunk processing: Process audio in small chunks as they arrive
        for immediate lip-sync response (like a real conversation)
        """
        sample_rate = 24000  # OpenAI TTS default (24kHz)
        
        logger.info("🎙️ REAL-TIME lip-sync processing enabled...")
        
        # Check if avatar is ready
        avatar_session = self.avatar_session_ref.get("session")
        if not avatar_session or not avatar_session.avatar:
            logger.warning("⚠️ Avatar not ready - streaming without lip-sync")
            async for chunk in self.stream:
                yield chunk
            return
        
        avatar = avatar_session.avatar
        logger.info("✅ Avatar ready - processing lip-sync in real-time!")
        
        # Stream and process audio chunks in real-time
        async for chunk in self.stream:
            # Yield chunk immediately for audio playback (no delay!)
            yield chunk
            
            # Process audio chunk immediately for lip-sync
            if hasattr(chunk, 'frame') and chunk.frame:
                try:
                    # Convert audio data
                    audio_data = np.frombuffer(chunk.frame.data, dtype=np.int16)
                    audio_float = audio_data.astype(np.float32) / 32768.0
                    
                    # Resample to 16kHz for MuseTalk
                    audio_16k = librosa.resample(
                        audio_float,
                        orig_sr=sample_rate,
                        target_sr=16000
                    )
                    
                    # Send to avatar immediately for real-time processing
                    avatar.add_audio(audio_16k)
                    
                except Exception as e:
                    logger.error(f"❌ Real-time lip-sync chunk error: {e}")
        
        logger.info("✅ Audio stream complete!")
    
    async def _generate_and_stream_frames(self, audio_data: np.ndarray):
        """Generate frames using latent diffusion (same as TTSWithLatentDiffusionLipSync)"""
        avatar_session = self.avatar_session_ref.get("session")
        if not avatar_session or not avatar_session.avatar:
            return
        
        avatar = avatar_session.avatar
        
        try:
            # Extract Whisper features
            logger.info("🎵 Extracting Whisper features...")
            whisper_input_features, librosa_length = avatar.audio_processor.get_audio_feature_from_array(
                audio_data,
                16000,
                weight_dtype=avatar.weight_dtype
            )
            
            whisper_chunks = avatar.audio_processor.get_whisper_chunk(
                whisper_input_features,
                avatar.device,
                avatar.weight_dtype,
                avatar.whisper,
                librosa_length,
                fps=avatar.fps,
                audio_padding_length_left=2,
                audio_padding_length_right=2,
            )
            
            num_frames = len(whisper_chunks)
            logger.info(f"🎬 Processing {num_frames} frames through latent diffusion...")
            
            import time
            start_time = time.time()
            
            # Generate ALL frames
            from musetalk.utils.blending import get_image_blending
            import copy
            import cv2
            
            for i in range(num_frames):
                try:
                    # Get latent
                    idx = i % len(avatar.input_latent_list_cycle)
                    latent = avatar.input_latent_list_cycle[idx].to(
                        device=avatar.device,
                        dtype=avatar.unet.model.dtype
                    )
                    
                    while len(latent.shape) > 4:
                        latent = latent.squeeze(0)
                    if len(latent.shape) == 3:
                        latent = latent.unsqueeze(0)
                    
                    # Prepare whisper feature
                    whisper_feature = whisper_chunks[i].to(avatar.device)
                    if len(whisper_feature.shape) == 2:
                        whisper_feature = whisper_feature.unsqueeze(0)
                    elif len(whisper_feature.shape) > 3:
                        while len(whisper_feature.shape) > 3:
                            whisper_feature = whisper_feature.squeeze(1)
                    
                    # Latent diffusion: UNet + VAE
                    with torch.no_grad():
                        audio_feature = avatar.pe(whisper_feature)
                        pred_latents = avatar.unet.model(
                            latent,
                            avatar.timesteps,
                            encoder_hidden_states=audio_feature
                        ).sample
                        
                        pred_latents = pred_latents.to(
                            device=avatar.device,
                            dtype=avatar.vae.vae.dtype
                        )
                        recon = avatar.vae.decode_latents(pred_latents)
                        
                        if len(recon) > 0:
                            res_frame = recon[0]
                            bbox = avatar.coord_list_cycle[idx]
                            ori_frame = copy.deepcopy(avatar.frame_list_cycle[idx])
                            x1, y1, x2, y2 = bbox
                            
                            res_frame_resized = cv2.resize(
                                res_frame.astype(np.uint8),
                                (x2 - x1, y2 - y1)
                            )
                            
                            mask = avatar.mask_list_cycle[idx]
                            mask_crop_box = avatar.mask_coords_list_cycle[idx]
                            
                            final_frame = get_image_blending(
                                ori_frame,
                                res_frame_resized,
                                bbox,
                                mask,
                                mask_crop_box
                            )
                            
                            # Queue frame
                            if avatar.frame_queue.full():
                                try:
                                    avatar.frame_queue.get_nowait()
                                except:
                                    pass
                            avatar.frame_queue.put(final_frame)
                    
                    if (i + 1) % 10 == 0:
                        elapsed = time.time() - start_time
                        fps = (i + 1) / elapsed
                        logger.info(f"   Progress: {i+1}/{num_frames} ({fps:.1f} fps)")
                        
                except Exception as e:
                    logger.error(f"❌ Frame {i} error: {e}")
            
            generation_time = time.time() - start_time
            logger.info(f"✅ Generated {num_frames} frames in {generation_time:.2f}s ({num_frames/generation_time:.1f} fps)")
            
        except Exception as e:
            logger.error(f"❌ Frame generation error: {e}", exc_info=True)
    
    def push_text(self, text: str):
        """Push text to stream (synchronous for LiveKit compatibility)"""
        self.text = text
        if hasattr(self.stream, 'push_text'):
            self.stream.push_text(text)
    
    async def flush(self):
        """Flush stream"""
        if hasattr(self.stream, 'flush'):
            await self.stream.flush()
    
    async def aclose(self):
        """Close stream"""
        if hasattr(self.stream, 'aclose'):
            await self.stream.aclose()


class TTSWithLatentDiffusionLipSync:
    """
    TTS Wrapper that generates perfect lip-sync using latent diffusion approach
    Key: Process COMPLETE utterances (not tiny chunks) for accurate Whisper features
    """
    
    def __init__(self, base_tts, avatar_session_ref: dict):
        self.base_tts = base_tts
        self.avatar_session_ref = avatar_session_ref
    
    def __getattr__(self, name):
        """Delegate all missing attributes to base TTS (including event emitter methods)"""
        return getattr(self.base_tts, name)
        
    @property
    def capabilities(self):
        """Return capabilities from base TTS"""
        return self.base_tts.capabilities
    
    @property
    def sample_rate(self):
        """Return sample rate from base TTS"""
        return self.base_tts.sample_rate
    
    @property
    def num_channels(self):
        """Return num channels from base TTS"""
        return self.base_tts.num_channels
    
    def stream(self, **kwargs):
        """Return wrapped stream for LiveKit compatibility with lip-sync"""
        return TTSStreamWrapper(self.base_tts.stream(**kwargs), self.avatar_session_ref)
        
    def synthesize(self, text: str, **kwargs):
        """
        Synthesize speech - wrap with lip-sync stream
        """
        logger.info(f"🎯 TTS Synthesis (with lip-sync): {text[:50]}...")
        # Get base TTS stream and wrap it for lip-sync
        base_stream = self.base_tts.synthesize(text, **kwargs)
        # Wrap with our stream wrapper to intercept audio
        return TTSStreamWrapper(base_stream, self.avatar_session_ref)
    
    async def _wrap_with_lipsync(self, audio_stream, text: str):
        """Process complete audio utterance for perfect lip-sync"""
        
        # Step 1: Collect COMPLETE audio from TTS (buffer it!)
        logger.info("📥 Collecting complete TTS audio...")
        audio_chunks = []
        audio_chunk_objects = []  # Keep original chunks for playback
        sample_rate = 24000  # ElevenLabs default
        
        async for audio_chunk in audio_stream:
            if hasattr(audio_chunk, 'frame'):
                # Collect audio data
                audio_data = np.frombuffer(audio_chunk.frame.data, dtype=np.int16)
                audio_chunks.append(audio_data)
                audio_chunk_objects.append(audio_chunk)
            else:
                # Keep non-audio chunks (metadata, etc.)
                audio_chunk_objects.append(audio_chunk)
        
        logger.info(f"✅ Collected {len(audio_chunks)} audio chunks")
        
        # Step 2: Generate VIDEO FRAMES FIRST (before audio playback)
        if audio_chunks and self.avatar_session_ref.get("session"):
            try:
                full_audio = np.concatenate(audio_chunks)
                
                # Resample to 16kHz for MuseTalk
                audio_float = full_audio.astype(np.float32) / 32768.0
                audio_16k = librosa.resample(
                    audio_float,
                    orig_sr=sample_rate,
                    target_sr=16000
                )
                
                logger.info(f"🎬 Generating ALL video frames BEFORE audio playback...")
                logger.info(f"   Utterance duration: {len(audio_16k)/16000:.2f}s")
                
                # Generate ALL frames at once (proper latent diffusion)
                # This ensures video is ready before audio starts
                await self._generate_and_stream_frames(audio_16k, text)
                
                logger.info("✅ All video frames generated and queued!")
                
                # Verify frames are in queue
                avatar_session = self.avatar_session_ref.get("session")
                if avatar_session and avatar_session.avatar:
                    queue_size = avatar_session.avatar.frame_queue.qsize()
                    logger.info(f"📊 Frame queue status: {queue_size} frames ready")
                    
                    if queue_size == 0:
                        logger.warning("⚠️ No frames in queue! Check frame generation.")
                    else:
                        logger.info(f"✅ Video is ready with {queue_size} frames!")
                
            except Exception as e:
                logger.error(f"❌ Lip-sync error: {e}", exc_info=True)
        
        # Step 3: NOW yield audio chunks for playback
        # Video frames are already in queue, ready to stream
        logger.info("🔊 Starting audio playback NOW (video frames ready)...")
        for audio_chunk in audio_chunk_objects:
            yield audio_chunk
        
        logger.info("✅ Audio playback complete!")
    
    async def _generate_and_stream_frames(self, audio_data: np.ndarray, text: str):
        """
        Generate frames using latent diffusion approach (like video_stitcher)
        """
        avatar_session = self.avatar_session_ref.get("session")
        if not avatar_session or not avatar_session.avatar:
            return
        
        avatar = avatar_session.avatar
        
        try:
            # Extract Whisper features from COMPLETE audio
            logger.info("🎵 Extracting Whisper features from complete utterance...")
            whisper_input_features, librosa_length = avatar.audio_processor.get_audio_feature_from_array(
                audio_data,
                16000,
                weight_dtype=avatar.weight_dtype
            )
            
            whisper_chunks = avatar.audio_processor.get_whisper_chunk(
                whisper_input_features,
                avatar.device,
                avatar.weight_dtype,
                avatar.whisper,
                librosa_length,
                fps=avatar.fps,
                audio_padding_length_left=2,
                audio_padding_length_right=2,
            )
            
            num_frames = len(whisper_chunks)
            logger.info(f"🎬 Generated {num_frames} Whisper features, processing through latent diffusion...")
            logger.info(f"⏱️  Estimated generation time: ~{num_frames * 0.03:.1f}s")
            
            # Generate ALL frames using latent diffusion (UNet + VAE)
            import time
            start_time = time.time()
            
            frames = []
            for i in range(num_frames):
                frame = await self._generate_single_frame(avatar, whisper_chunks[i], i)
                if frame is not None:
                    frames.append(frame)
                    
                # Log progress every 10 frames
                if (i + 1) % 10 == 0:
                    elapsed = time.time() - start_time
                    fps = (i + 1) / elapsed
                    logger.info(f"   Progress: {i+1}/{num_frames} frames ({fps:.1f} fps)")
            
            generation_time = time.time() - start_time
            logger.info(f"✅ Generated {len(frames)} frames in {generation_time:.2f}s ({len(frames)/generation_time:.1f} fps)")
            
            # Queue ALL frames for streaming
            logger.info(f"📤 Queuing {len(frames)} frames for playback...")
            for frame in frames:
                if avatar.frame_queue.full():
                    try:
                        avatar.frame_queue.get_nowait()
                    except:
                        pass
                avatar.frame_queue.put(frame)
            
            logger.info(f"🎭 Latent diffusion lip-sync complete! Frames ready for streaming.")
            
        except Exception as e:
            logger.error(f"❌ Frame generation error: {e}", exc_info=True)
    
    async def _generate_single_frame(self, avatar, whisper_feature, frame_idx: int):
        """Generate single frame using latent diffusion (UNet + VAE)"""
        from musetalk.utils.blending import get_image_blending
        import copy
        import cv2
        
        try:
            # Get pre-computed latent (compressed avatar pose)
            idx = frame_idx % len(avatar.input_latent_list_cycle)
            latent = avatar.input_latent_list_cycle[idx].to(
                device=avatar.device,
                dtype=avatar.unet.model.dtype
            )
            
            # Ensure proper latent dimensions [1, 4, 32, 32]
            while len(latent.shape) > 4:
                latent = latent.squeeze(0)
            if len(latent.shape) == 3:
                latent = latent.unsqueeze(0)
            
            # Prepare whisper feature [1, seq_len, 384]
            whisper_feature = whisper_feature.to(avatar.device)
            if len(whisper_feature.shape) == 2:
                whisper_feature = whisper_feature.unsqueeze(0)
            elif len(whisper_feature.shape) > 3:
                while len(whisper_feature.shape) > 3:
                    whisper_feature = whisper_feature.squeeze(1)
            
            # LATENT DIFFUSION: UNet modifies latent based on audio
            with torch.no_grad():
                # Positional encoding of audio features
                audio_feature = avatar.pe(whisper_feature)
                
                # UNet: Combine latent + audio → modified latent
                pred_latents = avatar.unet.model(
                    latent,
                    avatar.timesteps,
                    encoder_hidden_states=audio_feature
                ).sample
                
                # VAE: Decode latent → pixel image
                pred_latents = pred_latents.to(
                    device=avatar.device,
                    dtype=avatar.vae.vae.dtype
                )
                recon = avatar.vae.decode_latents(pred_latents)
                
                if len(recon) > 0:
                    res_frame = recon[0]
                    
                    # Blend with original frame
                    bbox = avatar.coord_list_cycle[idx]
                    ori_frame = copy.deepcopy(avatar.frame_list_cycle[idx])
                    x1, y1, x2, y2 = bbox
                    
                    res_frame_resized = cv2.resize(
                        res_frame.astype(np.uint8),
                        (x2 - x1, y2 - y1)
                    )
                    
                    mask = avatar.mask_list_cycle[idx]
                    mask_crop_box = avatar.mask_coords_list_cycle[idx]
                    
                    final_frame = get_image_blending(
                        ori_frame,
                        res_frame_resized,
                        bbox,
                        mask,
                        mask_crop_box
                    )
                    
                    return final_frame
                    
        except Exception as e:
            logger.error(f"❌ Frame {frame_idx} generation failed: {e}")
            return None
        
        return None


class AvatarAssistant(Agent):
    """AI Assistant with MuseTalk Avatar"""
    
    from musetalk_livekit import AvatarSession
    def __init__(self, avatar_session: AvatarSession) -> None:
        super().__init__(
            instructions=(
                "You are a helpful AI assistant with a photorealistic avatar. "
                "You can see and hear the user, and respond naturally in conversation. "
                "Keep your responses concise and conversational. "
                "Be friendly, engaging, and helpful."
            )
        )
        self.avatar_session = avatar_session


async def entrypoint(ctx: agents.JobContext):
    """Main entry point for the voice agent with avatar - Latent Diffusion Approach"""
    
    logger.info("=" * 60)
    logger.info("🎬 INITIALIZATION SEQUENCE:")
    logger.info("   1️⃣  Load Avatar FIRST (so you can see it!)")
    logger.info("   2️⃣  Setup STT (OpenAI Whisper)")
    logger.info("   3️⃣  Setup TTS (OpenAI gpt-4o-mini-tts)")
    logger.info("   4️⃣  Start conversation with lip-sync")
    logger.info("=" * 60)
    
    # Create LiveKit room connection
    await ctx.connect(auto_subscribe=agents.AutoSubscribe.AUDIO_ONLY)
    
    # ===================================================================
    # STEP 1: LOAD AVATAR FIRST (before anything else!)
    # ===================================================================
    logger.info("🎭 [1/4] Loading Avatar FIRST...")
    
    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        import gc
        gc.collect()
        logger.info(f"🧹 GPU memory cleared. Free: {torch.cuda.mem_get_info()[0] / 1024**3:.2f}GB")
    
    # Import and initialize avatar
    from musetalk_livekit import AvatarSession
    
    avatar_session = AvatarSession(
        avatar_id="avatar_3",  # Must match the prepared avatar name!
        video_path="./data/images/avatar_3",  # Path to image folder
        fps=30,
        width=512,
        height=512,
    )
    
    # Start avatar and publish video track
    logger.info("⏳ Loading MuseTalk models (UNet, VAE, Whisper, PE)...")
    await avatar_session.start(ctx, ctx.room)
    logger.info("✅ [1/4] Avatar loaded and visible! Video track published to LiveKit")
    
    # Avatar session reference for TTS
    avatar_session_ref = {"session": avatar_session}
    
    # ===================================================================
    # STEP 2-3: NOW setup STT and TTS (avatar is ready!)
    # ===================================================================
    logger.info("🎙️ [2/4] Setting up STT (OpenAI Whisper)...")
    stt = openai.STT(model="gpt-4o-transcribe")
    logger.info("✅ [2/4] STT Ready!")
    
    logger.info("🔊 [3/4] Setting up TTS (OpenAI gpt-4o-mini-tts)...")
    base_tts = openai.TTS(
        model="gpt-4o-mini-tts",
        voice="ash",
        instructions="Speak in a friendly and conversational tone.",
    )
    
    # Wrap TTS with real-time lip-sync (avatar is already loaded!)
    tts = TTSWithLatentDiffusionLipSync(base_tts, avatar_session_ref)
    logger.info("✅ [3/4] TTS Ready with real-time lip-sync!")
    
    # ===================================================================
    # STEP 4: Start agent session (everything is ready!)
    # ===================================================================
    logger.info("🤖 [4/4] Starting agent session...")
    session = AgentSession(
        stt=stt,
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=tts,
        vad=silero.VAD.load(),
    )
    
    await session.start(
        room=ctx.room,
        agent=AvatarAssistant(avatar_session),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )
    logger.info("✅ [4/4] Agent session started!")
    
    logger.info("=" * 60)
    logger.info("🎉 ALL SYSTEMS READY!")
    logger.info("   ✅ Avatar is VISIBLE and showing idle frame")
    logger.info("   ✅ STT listening for your voice")
    logger.info("   ✅ TTS ready to speak with lip-sync")
    logger.info("   ✅ Real-time conversation enabled!")
    logger.info("=" * 60)
    
    # Send greeting (avatar is visible and ready!)
    logger.info("👋 Sending greeting...")
    await session.generate_reply(
        instructions="Greet the user briefly and naturally."
    )
    
    # Keep the session running
    try:
        await asyncio.Future()  # Run forever
    except asyncio.CancelledError:
        # Cleanup on shutdown
        if avatar_session_ref["session"]:
            await avatar_session_ref["session"].stop()
            logger.info("Avatar session stopped")
        raise

if __name__ == "__main__":
    try:
        logger.info("🚀 Starting MuseTalk Avatar Agent...")
        agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
    except Exception as e:
        logger.error(f"❌ Agent failed to start: {e}", exc_info=True)
        raise
