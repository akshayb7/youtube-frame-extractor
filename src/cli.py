#!/usr/bin/env python3
"""
Command-line interface for youtube-frame-extractor.
"""

import argparse
import sys
from pathlib import Path

from src.downloader import YouTubeDownloader, DownloadError
from src.extractor import FrameExtractor, ExtractionError


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="youtube-frame-extractor",
        description="Extract unique frames from YouTube shorts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic extraction
  python -m src.cli "https://youtube.com/shorts/abc123"
  
  # Custom output directory
  python -m src.cli "https://youtube.com/shorts/abc123" -o ./my_frames
  
  # Adjust sensitivity
  python -m src.cli "https://youtube.com/shorts/abc123" --threshold 3
  
  # Disable smart filtering
  python -m src.cli "https://youtube.com/shorts/abc123" --no-smart-filter
        """
    )
    
    parser.add_argument(
        "url",
        help="YouTube short URL"
    )
    parser.add_argument(
        "-o", "--output",
        default="./extracted_frames",
        help="Output directory (default: ./extracted_frames)"
    )
    parser.add_argument(
        "-t", "--threshold",
        type=int,
        default=5,
        help="Similarity threshold (default: 5, range: 0-64)"
    )
    parser.add_argument(
        "--skip-start",
        type=float,
        default=None,
        help="Seconds to skip at start (auto-calculated if not provided)"
    )
    parser.add_argument(
        "--skip-end",
        type=float,
        default=None,
        help="Seconds to skip at end (auto-calculated if not provided)"
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=0.5,
        help="Minimum seconds between frames (default: 0.5)"
    )
    parser.add_argument(
        "--no-smart-filter",
        action="store_true",
        help="Disable smart intro/outro/transition filtering"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress progress output"
    )
    
    args = parser.parse_args()
    
    if not args.quiet:
        print(f"📹 Downloading: {args.url}")
    
    # Download video
    try:
        with YouTubeDownloader() as downloader:
            result = downloader.download(args.url)
            
            if not args.quiet:
                print(f"✅ {result['title']}")
                print(f"   Duration: {result['duration']:.1f}s")
            
            # Extract frames
            extractor = FrameExtractor(
                output_dir=Path(args.output),
                similarity_threshold=args.threshold,
                min_frame_interval=args.min_interval,
                use_smart_filtering=not args.no_smart_filter
            )
            
            frames = extractor.extract_frames(
                video_path=result['video_path'],
                skip_start=args.skip_start,
                skip_end=args.skip_end
            )
            
            if not args.quiet:
                print(f"\n✅ Extracted {len(frames)} frames to {args.output}/")
            else:
                # Quiet mode: just print count
                print(len(frames))
            
            return 0
            
    except (DownloadError, ExtractionError) as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"❌ Unexpected error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())