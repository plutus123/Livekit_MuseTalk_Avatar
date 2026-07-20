"""
LiveKit Avatar Session for MuseTalk integration
"""

import asyncio
import numpy as np
from typing import Optional, Any
import logging
import cv2
from PIL import Image
import io
import time

from livekit import rtc
from livekit.agents import AgentSession
from livekit.rtc.video_frame import VideoFrame
from livekit.rtc.video_frame import proto_video
# from livekit.rtc.video_frame import VideoBufferType
from livekit.rtc.video_source import VideoSource
from .avatar import MuseTalkAvatar

logger = logging.getLogger(__name__)

class AvatarSession:
    """
    LiveKit Avatar Session that integrates MuseTalk with LiveKit agents
    """
    
    def __init__(
        self,
        avatar_id: str = "default",
        video_path: str = "./assets/demo/musk",
        fps: int = 25,
        width: int = 512,
        height: int = 512,
        device: str = "cuda:0",
        batch_size: int = 4,
        **kwargs
    ):
        """
        Initialize Avatar Session
        
        Args:
            avatar_id: Unique identifier for the avatar
            video_path: Path to reference video/images
            fps: Frames per second for video output
            width: Width of output video
            height: Height of output video
        """
        self.video_path = video_path
        self.fps = fps
        self.width = width
        self.height = height
        
        # Store parameters
        self.device = device
        self.batch_size = batch_size
        
        # Create MuseTalk avatar
        self.avatar = MuseTalkAvatar(
            avatar_id=avatar_id,
            video_path=video_path,
            fps=fps,
            device=device,
            batch_size=batch_size,
            width=width,
            height=height,
            **kwargs
        )
        
        # Note: Avatar loading happens asynchronously
        # We'll wait for it in the start() method
        
        self.video_track: Optional[rtc.LocalVideoTrack] = None
        self.room: Optional[rtc.Room] = None
        self.session: Optional[AgentSession] = None
        
        self._started = False
        self._video_task: Optional[asyncio.Task] = None
        self._audio_buffer = []
        self._last_audio_time = time.time()
        
        logger.info(f"AvatarSession initialized with avatar_id: {avatar_id}")
    
    async def start(
        self,
        session: AgentSession,
        room: rtc.Room,
        participant_identity: Optional[str] = None
    ):
        """
        Start the avatar session and join the room
        Args:
            session: The LiveKit agent session
            room: The LiveKit room to join
            participant_identity: Optional participant identity to send video to
        """
        if self._started:
            return
        
        # Wait for avatar to complete loading
        logger.info("Waiting for avatar to complete loading...")
        max_wait = 60  # Wait up to 60 seconds for loading
        for i in range(max_wait):
            await asyncio.sleep(1)
            if hasattr(self.avatar, 'loading_complete') and self.avatar.loading_complete:
                logger.info(f"Avatar loading completed after {i+1} seconds")
                break
            if i % 5 == 0:
                logger.info(f"Waiting for avatar to load... ({i}/{max_wait}s)")
                # Send a keep-alive to prevent timeout
                await asyncio.sleep(0)  # Yield control
        else:
            logger.warning("Avatar loading timed out, continuing anyway")
        
        self.session = session
        self.room = room
        
        # Start MuseTalk processing
        self.avatar.start_processing()
        
        # Create video source and track
        self.video_source = VideoSource(self.width, self.height)
        self.video_track = rtc.LocalVideoTrack.create_video_track(
            "avatar_video", self.video_source
        )
        
        # Publish video track to room
        try:
            await self.room.local_participant.publish_track(
                self.video_track,
                rtc.TrackPublishOptions(
                    source=rtc.TrackSource.SOURCE_CAMERA,
                )
            )
            logger.info("Published avatar video track to room")
        except Exception as e:
            logger.error(f"Failed to publish video track: {e}")
            return
        
        # Start video generation task
        self._video_task = asyncio.create_task(self._generate_video_frames())
        
        # Hook into agent's audio output
        # self._setup_audio_capture()
        # TODO: Re-enable audio capture once we have proper session object
        # self._setup_audio_capture()
        
        self._started = True
        logger.info("Avatar session started successfully")
    
    def _setup_audio_capture(self):
        """Setup audio capture from the agent's output"""
        # This hooks into the agent's audio output to capture what it's saying
        # We'll process this audio through MuseTalk
        
        if self.session:
            # Get the agent's audio handler
            original_speak = self.session.generate_reply
            
            async def wrapped_speak(*args, **kwargs):
                # Call original method
                result = await original_speak(*args, **kwargs)
                
                # Capture audio if available
                # This is where we'd capture the synthesized audio
                # For now, we'll simulate with random audio
                
                return result
            
            # Replace the method
            self.session.generate_reply = wrapped_speak
    
    async def _generate_video_frames(self):
        """Generate and publish video frames continuously"""
        frame_duration = 1.0 / self.fps
        
        while self._started:
            try:
                start_time = asyncio.get_event_loop().time()
                
                # Get frame from MuseTalk
                frame = self.avatar.get_frame()
                
                if frame is not None:
                    # Resize frame to match output dimensions
                    if frame.shape[:2] != (self.height, self.width):
                        frame = cv2.resize(frame, (self.width, self.height))
                    
                    # Convert BGR to RGBA
                    if len(frame.shape) == 2:
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGBA)
                    elif frame.shape[2] == 3:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
                    
                    # Create VideoFrame
                    video_frame = VideoFrame(
                        width=self.width,
                        height=self.height,
                        type=proto_video.VideoBufferType.RGBA,
                        data=frame.tobytes()
                    )
                    
                    # Capture frame to video source
                    self.video_source.capture_frame(video_frame)
                
                # Calculate sleep time to maintain FPS
                elapsed = asyncio.get_event_loop().time() - start_time
                sleep_time = max(0, frame_duration - elapsed)
                await asyncio.sleep(sleep_time)
                
            except Exception as e:
                logger.error(f"Error generating video frame: {e}")
                await asyncio.sleep(frame_duration)
    
    def process_audio(self, audio_data: np.ndarray, sample_rate: int = 16000):
        """
        Process audio data through MuseTalk
        
        Args:
            audio_data: Audio data as numpy array
            sample_rate: Sample rate of the audio
        """
        if self.avatar:
            # Resample to 16kHz if needed
            if sample_rate != 16000:
                import librosa
                audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)
                logger.debug(f"🔄 Resampled audio from {sample_rate}Hz to 16000Hz")
            
            self.avatar.add_audio(audio_data)
            self._last_audio_time = time.time()
    
    async def process_audio_stream(self, audio_stream):
        """
        Process an audio stream through MuseTalk
        
        Args:
            audio_stream: Async generator yielding audio chunks
        """
        async for audio_chunk in audio_stream:
            self.process_audio(audio_chunk)
    
    async def stop(self):
        """Stop the avatar session and cleanup resources"""
        if not self._started:
            return
        
        self._started = False
        
        # Stop video generation task
        if self._video_task:
            self._video_task.cancel()
            try:
                await self._video_task
            except asyncio.CancelledError:
                pass
        
        # Unpublish video track
        if self.room and self.video_track:
            try:
                await self.room.local_participant.unpublish_track(self.video_track.sid)
            except:
                pass
        
        # Stop MuseTalk processing
        if self.avatar:
            self.avatar.stop_processing()
        
        logger.info("Avatar session stopped")
    
    async def handle_interruption(self):
        """Handle interruption in the conversation"""
        # Clear audio queue when interrupted
        if self.avatar:
            while not self.avatar.audio_queue.empty():
                try:
                    self.avatar.audio_queue.get_nowait()
                except:
                    break
        logger.debug("Handled interruption in avatar session")
    
    async def __aenter__(self):
        """Async context manager entry"""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.stop()
