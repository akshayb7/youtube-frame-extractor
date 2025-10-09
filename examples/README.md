# Examples

## Basic Extraction

Simple example showing how to download and extract frames:
```bash
python examples/basic_extraction.py "https://youtube.com/shorts/abc123"
```

## Using as a Library

```python
from src.downloader import YouTubeDownloader
from src.extractor import FrameExtractor
from pathlib import Path

# Download video
with YouTubeDownloader() as dl:
    result = dl.download("https://youtube.com/shorts/abc123")
    
    # Extract frames
    extractor = FrameExtractor(Path("./frames"))
    frames = extractor.extract_frames(result['video_path'])
    
    print(f"Extracted {len(frames)} frames")
```