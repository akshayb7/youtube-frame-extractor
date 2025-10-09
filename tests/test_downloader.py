"""
Tests for YouTube downloader module.
"""

import pytest
from pathlib import Path
from src.downloader import YouTubeDownloader, DownloadError


class TestYouTubeDownloader:
    """Test cases for YouTubeDownloader class."""
    
    def test_downloader_initialization(self, tmp_path):
        """Test downloader initializes correctly."""
        downloader = YouTubeDownloader(output_dir=tmp_path)
        assert downloader.output_dir == tmp_path
        assert downloader.output_dir.exists()
    
    def test_downloader_temp_directory(self):
        """Test downloader creates temp directory when none provided."""
        downloader = YouTubeDownloader()
        assert downloader.output_dir.exists()
    
    def test_invalid_url_raises_error(self, tmp_path):
        """Test that invalid URL raises DownloadError."""
        downloader = YouTubeDownloader(output_dir=tmp_path)
        
        # Test with a clearly invalid URL that yt-dlp cannot process
        with pytest.raises(DownloadError):
            downloader.download("not-a-valid-url-at-all")
    
    def test_context_manager(self):
        """Test downloader works as context manager."""
        with YouTubeDownloader() as downloader:
            assert downloader.output_dir.exists()
    
    @pytest.mark.integration
    def test_real_download(self, tmp_path, request):
        """
        Test downloading a real YouTube video.
        
        Run with: pytest --run-integration
        Skip by default to avoid network calls in regular test runs.
        """
        # Skip if --run-integration flag not provided
        if not request.config.getoption("--run-integration"):
            pytest.skip("Use --run-integration to run this test")
        
        # Use a short, stable test video 
        test_url = "https://www.youtube.com/shorts/41iWg91yFv0"
        
        downloader = YouTubeDownloader(output_dir=tmp_path)
        result = downloader.download(test_url)
        
        assert result['video_path'].exists()
        assert result['title'] is not None
        assert result['duration'] > 0
        assert result['url'] == test_url
        
        # Cleanup
        downloader.cleanup(result['video_path'])
        assert not result['video_path'].exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])