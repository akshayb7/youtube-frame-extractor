"""
YouTube video downloader module.
Handles downloading YouTube shorts using yt-dlp.
"""

import os
import tempfile
from pathlib import Path
from typing import Dict, Optional
import yt_dlp


class DownloadError(Exception):
    """Raised when video download fails."""
    pass


class YouTubeDownloader:
    """Downloads YouTube videos using yt-dlp."""
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize downloader.
        
        Args:
            output_dir: Directory to save videos. If None, uses temp directory.
        """
        self.output_dir = output_dir or Path(tempfile.mkdtemp())
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def download(self, url: str, format_preference: str = "best") -> Dict[str, any]:
        """
        Download video from YouTube.
        
        Args:
            url: YouTube video URL (including shorts)
            format_preference: Video quality preference (default: "best")
        
        Returns:
            Dict containing:
                - video_path: Path to downloaded video
                - title: Video title
                - duration: Video duration in seconds
                - url: Original URL
        
        Raises:
            DownloadError: If download fails
        """
        # Configure yt-dlp options
        ydl_opts = {
            'format': format_preference,
            'outtmpl': str(self.output_dir / '%(id)s.%(ext)s'),
            'quiet': True,
            'no_warnings': True,
            'extract_flat': False,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Extract video info
                info = ydl.extract_info(url, download=True)
                
                if info is None:
                    raise DownloadError(f"Failed to extract info from {url}")
                
                # Construct video path
                video_id = info.get('id')
                ext = info.get('ext', 'mp4')
                video_path = self.output_dir / f"{video_id}.{ext}"
                
                if not video_path.exists():
                    raise DownloadError(f"Video file not found after download: {video_path}")
                
                return {
                    'video_path': video_path,
                    'title': info.get('title', 'Unknown'),
                    'duration': info.get('duration', 0),
                    'url': url,
                    'video_id': video_id,
                }
                
        except yt_dlp.DownloadError as e:
            raise DownloadError(f"Download failed for {url}: {str(e)}") from e
        except Exception as e:
            raise DownloadError(f"Unexpected error downloading {url}: {str(e)}") from e
    
    def cleanup(self, video_path: Path) -> None:
        """
        Delete downloaded video file.
        
        Args:
            video_path: Path to video file to delete
        """
        if video_path.exists():
            video_path.unlink()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup temp directory."""
        # Clean up all files in output directory if it's a temp directory
        if self.output_dir.parent == Path(tempfile.gettempdir()):
            for file in self.output_dir.glob("*"):
                file.unlink()
            self.output_dir.rmdir()
