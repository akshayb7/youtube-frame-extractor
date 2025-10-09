"""
Frame extraction module.
Extracts and deduplicates frames from video files.
"""

from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import imagehash
from tqdm import tqdm


class ExtractionError(Exception):
    """Raised when frame extraction fails."""
    pass


class FrameExtractor:
    """Extracts unique frames from video files."""
    
    def __init__(
        self,
        output_dir: Path,
        similarity_threshold: int = 5,
        min_frame_interval: float = 0.5
    ):
        """
        Initialize frame extractor.
        
        Args:
            output_dir: Directory to save extracted frames
            similarity_threshold: pHash difference threshold (0-64, lower = more similar)
            min_frame_interval: Minimum seconds between extracted frames
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.similarity_threshold = similarity_threshold
        self.min_frame_interval = min_frame_interval
    
    def extract_frames(
        self,
        video_path: Path,
        skip_start: float = 0.0,
        skip_end: float = 0.0
    ) -> List[Path]:
        """
        Extract unique frames from video.
        
        Args:
            video_path: Path to video file
            skip_start: Seconds to skip at start (for intro)
            skip_end: Seconds to skip at end (for outro)
        
        Returns:
            List of paths to extracted frame images
        
        Raises:
            ExtractionError: If extraction fails
        """
        if not video_path.exists():
            raise ExtractionError(f"Video file not found: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ExtractionError(f"Failed to open video: {video_path}")
        
        try:
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            # Calculate frame range to process
            start_frame = int(skip_start * fps)
            end_frame = total_frames - int(skip_end * fps)
            
            print(f"Video info: {duration:.1f}s, {fps:.1f} fps, {total_frames} frames")
            print(f"Processing frames {start_frame} to {end_frame}")
            
            # Extract and deduplicate frames
            extracted_frames = []
            prev_hash = None
            last_extracted_time = -999  # Force first frame
            frame_count = 0
            
            # Set starting position
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            with tqdm(total=end_frame - start_frame, desc="Extracting frames") as pbar:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_number = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    
                    # Stop if past end frame
                    if frame_number >= end_frame:
                        break
                    
                    current_time = frame_number / fps
                    
                    # Check minimum time interval
                    if current_time - last_extracted_time < self.min_frame_interval:
                        pbar.update(1)
                        continue
                    
                    # Check if frame is unique using perceptual hash
                    is_unique, frame_hash = self._is_unique_frame(frame, prev_hash)
                    
                    if is_unique:
                        # Save frame
                        frame_path = self._save_frame(frame, frame_number, current_time)
                        extracted_frames.append(frame_path)
                        
                        prev_hash = frame_hash
                        last_extracted_time = current_time
                        frame_count += 1
                    
                    pbar.update(1)
            
            print(f"✅ Extracted {frame_count} unique frames")
            return extracted_frames
            
        finally:
            cap.release()
    
    def _is_unique_frame(
        self,
        frame: np.ndarray,
        prev_hash: Optional[imagehash.ImageHash]
    ) -> Tuple[bool, imagehash.ImageHash]:
        """
        Check if frame is sufficiently different from previous frame.
        
        Args:
            frame: Current frame (BGR numpy array)
            prev_hash: Hash of previous frame, or None
        
        Returns:
            Tuple of (is_unique, current_hash)
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(frame_rgb)
        
        # Compute perceptual hash
        current_hash = imagehash.phash(pil_image)
        
        # First frame is always unique
        if prev_hash is None:
            return True, current_hash
        
        # Compare with previous frame
        hash_diff = abs(current_hash - prev_hash)
        is_unique = hash_diff >= self.similarity_threshold
        
        return is_unique, current_hash
    
    def _save_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp: float
    ) -> Path:
        """
        Save frame to disk.
        
        Args:
            frame: Frame to save (BGR numpy array)
            frame_number: Frame number in video
            timestamp: Time in seconds
        
        Returns:
            Path to saved frame
        """
        # Generate filename
        filename = f"frame_{frame_number:06d}.png"
        frame_path = self.output_dir / filename
        
        # Save frame
        cv2.imwrite(str(frame_path), frame)
        
        return frame_path


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python extractor.py <video_path>")
        sys.exit(1)
    
    video_path = Path(sys.argv[1])
    output_dir = Path("./frames")
    
    extractor = FrameExtractor(output_dir=output_dir)
    
    try:
        frames = extractor.extract_frames(
            video_path=video_path,
            skip_start=2.0,  # Skip 2 seconds at start
            skip_end=2.0     # Skip 2 seconds at end
        )
        print(f"\n✅ Extracted {len(frames)} frames to {output_dir}")
        
    except ExtractionError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)