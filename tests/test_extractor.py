"""Tests for frame extractor module."""

import pytest
from pathlib import Path
from src.extractor import FrameExtractor, ExtractionError


class TestFrameExtractor:
    """Test cases for FrameExtractor class."""
    
    def test_extractor_initialization(self, tmp_path):
        """Test extractor initializes correctly."""
        extractor = FrameExtractor(output_dir=tmp_path)
        assert extractor.output_dir == tmp_path
        assert extractor.output_dir.exists()
        assert extractor.similarity_threshold == 5
        assert extractor.min_frame_interval == 0.5
    
    def test_custom_parameters(self, tmp_path):
        """Test custom parameters are set correctly."""
        extractor = FrameExtractor(
            output_dir=tmp_path,
            similarity_threshold=10,
            min_frame_interval=1.0,
            use_smart_filtering=False
        )
        assert extractor.similarity_threshold == 10
        assert extractor.min_frame_interval == 1.0
        assert extractor.use_smart_filtering == False
    
    def test_nonexistent_video_raises_error(self, tmp_path):
        """Test that nonexistent video raises error."""
        extractor = FrameExtractor(output_dir=tmp_path)
        
        with pytest.raises(ExtractionError):
            extractor.extract_frames(Path("/nonexistent/video.mp4"))
