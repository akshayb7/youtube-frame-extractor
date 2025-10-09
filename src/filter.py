"""
Frame filtering module.
Detects and filters intro/outro frames, transitions, and irrelevant content.
"""

import cv2
import numpy as np
from typing import Tuple, Optional



class FrameFilter:
    """Intelligent frame filtering for video content."""
    
    def __init__(self):
        """Initialize frame filter."""
        pass
    
    def is_likely_intro_outro(
        self,
        frame: np.ndarray,
        frame_time: float,
        total_duration: float
    ) -> Tuple[bool, str]:
        """
        Detect if frame is likely intro/outro content.
        
        Uses multiple heuristics:
        1. Solid color backgrounds (common in intros)
        2. High text-to-image ratio
        3. Very first/last seconds
        4. Darkness/brightness extremes
        
        Args:
            frame: Frame as BGR numpy array
            frame_time: Timestamp of frame in seconds
            total_duration: Total video duration in seconds
        
        Returns:
            Tuple of (is_intro_outro, reason)
        """
        # Heuristic 1: Very first/last frames (0.5s buffer)
        if frame_time < 0.5:
            return True, "first_0.5s"
        if frame_time > (total_duration - 0.5):
            return True, "last_0.5s"
        
        # Heuristic 2: Solid/near-solid color background
        if self._is_solid_color(frame):
            return True, "solid_background"
        
        # Heuristic 3: Extreme brightness (full white/black screens)
        if self._is_extreme_brightness(frame):
            return True, "extreme_brightness"
        
        # Heuristic 4: High contrast with very little detail (title cards)
        if self._is_text_heavy(frame):
            return True, "text_heavy"
        
        return False, "content"
    
    def _is_solid_color(self, frame: np.ndarray, threshold: float = 0.02) -> bool:
        """
        Check if frame is mostly a solid color.
        
        Args:
            frame: BGR image
            threshold: Standard deviation threshold (lower = more uniform)
        
        Returns:
            True if frame is mostly solid color
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate standard deviation
        std = np.std(gray) / 255.0  # Normalize to 0-1
        
        return std < threshold
    
    def _is_extreme_brightness(self, frame: np.ndarray) -> bool:
        """
        Check if frame is extremely bright or dark.
        
        Args:
            frame: BGR image
        
        Returns:
            True if frame is extreme brightness
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        
        # Very dark (< 10/255) or very bright (> 245/255)
        return mean_brightness < 10 or mean_brightness > 245
    
    def _is_text_heavy(self, frame: np.ndarray, edge_threshold: float = 0.15) -> bool:
        """
        Detect if frame is text-heavy (like title cards).
        
        Uses edge detection - text has lots of edges but little gradient variety.
        
        Args:
            frame: BGR image
            edge_threshold: Threshold for edge detection
        
        Returns:
            True if frame appears to be mostly text
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = np.sum(edges > 0) / edges.size
        
        # High edge ratio but low color variance = text on plain background
        color_variance = np.std(frame) / 255.0
        
        return edge_ratio > edge_threshold and color_variance < 0.3
    
    def is_transition_frame(
        self,
        frame: np.ndarray,
        prev_frame: Optional[np.ndarray]
    ) -> Tuple[bool, str]:
        """
        Detect if frame is part of a transition effect.
        
        Detects:
        - Dissolves (intermediate transparency)
        - Fades (brightness changes)
        - Wipes (partial screen changes)
        
        Args:
            frame: Current frame (BGR)
            prev_frame: Previous frame (BGR), or None
        
        Returns:
            Tuple of (is_transition, transition_type)
        """
        if prev_frame is None:
            return False, "none"
        
        # Check for sudden brightness changes (fades)
        curr_brightness = np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        prev_brightness = np.mean(cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY))
        brightness_change = abs(curr_brightness - prev_brightness)
        
        if brightness_change > 50:  # Significant brightness change
            return True, "fade"
        
        # Check for dissolve (high variance in difference)
        diff = cv2.absdiff(frame, prev_frame)
        diff_variance = np.std(diff)
        
        if diff_variance > 40:
            return True, "dissolve"
        
        return False, "none"
    
    def detect_ui_presence(self, frame: np.ndarray) -> Tuple[bool, float]:
        """
        Detect if frame likely contains editing UI elements.
        
        UI elements typically have:
        - Straight lines (sliders, panels)
        - Circular elements (color wheels)
        - Text labels
        - High contrast regions
        
        Args:
            frame: BGR image
        
        Returns:
            Tuple of (has_ui, confidence)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect straight lines (Hough transform)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=50,
            minLineLength=30,
            maxLineGap=10
        )
        
        line_count = len(lines) if lines is not None else 0
        
        # Detect circles (color wheels, buttons)
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=30,
            param1=50,
            param2=30,
            minRadius=10,
            maxRadius=100
        )
        
        circle_count = len(circles[0]) if circles is not None else 0
        
        # Calculate confidence
        # More lines and circles = more likely UI
        ui_score = min(1.0, (line_count / 20) + (circle_count / 5))
        has_ui = ui_score > 0.3
        
        return has_ui, ui_score


def adaptive_skip_times(duration: float) -> Tuple[float, float]:
    """
    Calculate adaptive skip times based on video duration.
    
    Shorts vary in length (15s to 60s), so we use proportional skipping:
    - Very short (< 20s): Skip 1s each end
    - Short (20-40s): Skip 1.5s each end  
    - Medium (40-60s): Skip 2s each end
    - Long (> 60s): Skip 2.5s each end
    
    Args:
        duration: Video duration in seconds
    
    Returns:
        Tuple of (skip_start, skip_end) in seconds
    """
    if duration < 20:
        return 1.0, 1.0
    elif duration < 40:
        return 1.5, 1.5
    elif duration < 60:
        return 2.0, 2.0
    else:
        return 2.5, 2.5


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python filter.py <video_path>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    # Test filtering
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    print(f"Video: {duration:.1f}s")
    print(f"Adaptive skip times: {adaptive_skip_times(duration)}")
    
    filter = FrameFilter()
    
    # Test first 10 frames
    for i in range(10):
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_time = i / fps
        is_intro, reason = filter.is_likely_intro_outro(frame, frame_time, duration)
        has_ui, confidence = filter.detect_ui_presence(frame)
        
        print(f"Frame {i} ({frame_time:.1f}s): intro/outro={is_intro} ({reason}), UI={has_ui} ({confidence:.2f})")
    
    cap.release()