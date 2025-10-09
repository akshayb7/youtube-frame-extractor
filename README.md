# YouTube Frame Extractor

Extract unique, meaningful frames from YouTube shorts. Intelligently filters out duplicate frames, transitions, and irrelevant content using perceptual hashing and smart filtering.

## Features

- ✅ Download YouTube shorts using yt-dlp
- ✅ Extract unique frames using perceptual hashing (pHash)
- ✅ Intelligent intro/outro detection (auto-adjusts to video length)
- ✅ Transition detection (fades, dissolves)
- ✅ Filter duplicates and similar frames
- ✅ Command-line interface and Python API
- ✅ Configurable similarity thresholds

## Use Cases

- Extract frames from photo editing tutorials for analysis
- Create datasets from video content
- Automate frame deduplication for video processing
- Build training data for computer vision models
- Archive key moments from short-form video content

## Installation

### Prerequisites

Install [uv](https://docs.astral.sh/uv/) - a fast Python package installer:

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or with pip
pip install uv
```

### Project Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/youtube-frame-extractor.git
cd youtube-frame-extractor

# Install dependencies (uv automatically creates and manages the virtual environment)
uv sync

# Activate the virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install with dev dependencies
uv sync --extra dev

# Install with notebook dependencies
uv sync --extra notebooks
```

## Quick Start

### Command Line Interface

```bash
# Install the package
uv sync

# Extract frames from a YouTube short
youtube-frame-extractor "https://youtube.com/shorts/abc123"

# Custom output directory
youtube-frame-extractor "https://youtube.com/shorts/abc123" -o ./my_frames

# Adjust sensitivity (lower = stricter)
youtube-frame-extractor "https://youtube.com/shorts/abc123" -t 3

# See all options
youtube-frame-extractor --help
```

### Python API

```python
from src.downloader import YouTubeDownloader
from src.extractor import FrameExtractor
from pathlib import Path

# Download video
with YouTubeDownloader() as downloader:
    result = downloader.download("https://youtube.com/shorts/abc123")
    
    # Extract frames
    extractor = FrameExtractor(output_dir=Path("./frames"))
    frames = extractor.extract_frames(
        video_path=result['video_path'],
        skip_start=2.0,  # Skip first 2 seconds
        skip_end=2.0     # Skip last 2 seconds
    )
    
    print(f"Extracted {len(frames)} unique frames")
```

See the `examples/` directory for more usage examples.

## Project Structure

```
youtube-frame-extractor/
├── src/
│   ├── downloader.py       # YouTube download logic
│   ├── extractor.py        # Frame extraction and deduplication
│   ├── comparator.py       # Frame comparison algorithms (TODO)
│   └── filter.py           # Transition/intro filtering (TODO)
├── tests/
│   └── test_downloader.py  # Unit tests
├── data/
│   └── sample_videos/      # Test videos
├── notebooks/              # Experimentation
└── docs/                   # Documentation
```

## Configuration

### Frame Extractor Parameters

- `similarity_threshold` (int, default=5): pHash difference threshold
  - Lower = stricter (fewer frames, only major changes)
  - Higher = more lenient (more frames, catches subtle changes)
  - Range: 0-64

- `min_frame_interval` (float, default=0.5): Minimum seconds between frames
  - Prevents extracting too many similar frames during slow changes

- `skip_start/skip_end` (float, auto-calculated): Seconds to skip at video start/end
  - Auto-adjusts based on video duration if not specified
  - Can be manually overridden for specific videos

- `use_smart_filtering` (bool, default=True): Enable intelligent filtering
  - Detects and removes intro/outro frames
  - Filters transition effects (fades, dissolves)
  - Identifies solid color backgrounds and text-heavy frames

## Development Status

### ✅ Completed
- [x] Project structure and setup
- [x] YouTube video download
- [x] Basic frame extraction
- [x] Perceptual hash comparison (pHash)
- [x] Frame deduplication
- [x] Adaptive intro/outro detection
- [x] Transition filtering
- [x] Command-line interface
- [x] Python API
- [x] Unit tests

### 📋 Future Enhancements
- [ ] SSIM comparison as alternative to pHash
- [ ] OCR integration for reading slider values
- [ ] Face detection to filter creator content
- [ ] Web interface for non-technical users
- [ ] Batch processing multiple videos
- [ ] Export metadata JSON

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test
pytest tests/test_downloader.py -v
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test
pytest tests/test_downloader.py -v

# Run integration tests (requires network)
pytest --run-integration
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- [yt-dlp](https://github.com/yt-dlp/yt-dlp) for YouTube downloads
- [imagehash](https://github.com/JohannesBuchner/imagehash) for perceptual hashing
- [OpenCV](https://opencv.org/) for video processing