from typing import Optional#!/usr/bin/env python3
"""
Test the complete frame extraction pipeline on a real YouTube short.
Use this to validate frame extraction on your target videos.
"""

import sys
from pathlib import Path
from src.downloader import YouTubeDownloader, DownloadError
from src.extractor import FrameExtractor, ExtractionError


def test_full_pipeline(
    youtube_url: str,
    output_dir: str = "./extracted_frames",
    similarity_threshold: int = 5,
    skip_start: Optional[float] = None,
    skip_end: Optional[float] = None,
    min_frame_interval: float = 0.5,
    smart_filtering: bool = True
):
    """
    Test the complete pipeline: download video → extract frames.
    
    Args:
        youtube_url: YouTube short URL
        output_dir: Where to save extracted frames
        similarity_threshold: pHash threshold (lower = stricter)
        skip_start: Seconds to skip at start (auto if None)
        skip_end: Seconds to skip at end (auto if None)
        min_frame_interval: Minimum seconds between frames
        smart_filtering: Enable intelligent intro/outro detection
    """
    print("=" * 70)
    print("YOUTUBE FRAME EXTRACTION PIPELINE TEST")
    print("=" * 70)
    print(f"\n📹 Video URL: {youtube_url}")
    print(f"📁 Output directory: {output_dir}")
    print(f"🔍 Similarity threshold: {similarity_threshold}")
    print(f"🧠 Smart filtering: {'enabled' if smart_filtering else 'disabled'}")
    if skip_start is not None or skip_end is not None:
        print(f"⏭️  Manual skip: start={skip_start}s, end={skip_end}s")
    else:
        print(f"⏭️  Skip times: auto-calculated based on video length")
    print(f"⏱️  Min frame interval: {min_frame_interval}s")
    print("\n" + "-" * 70)
    
    # Step 1: Download video
    print("\n[1/3] Downloading video...")
    try:
        with YouTubeDownloader() as downloader:
            result = downloader.download(youtube_url)
            
            print(f"✅ Downloaded successfully!")
            print(f"   Title: {result['title']}")
            print(f"   Duration: {result['duration']:.1f}s")
            print(f"   Path: {result['video_path']}")
            
            video_path = result['video_path']
            video_title = result['title']
            video_duration = result['duration']
            
            # Step 2: Extract frames
            print("\n[2/3] Extracting unique frames...")
            output_path = Path(output_dir)
            extractor = FrameExtractor(
                output_dir=output_path,
                similarity_threshold=similarity_threshold,
                min_frame_interval=min_frame_interval,
                use_smart_filtering=smart_filtering
            )
            
            try:
                frames = extractor.extract_frames(
                    video_path=video_path,
                    skip_start=skip_start,
                    skip_end=skip_end
                )
                
                # Step 3: Summary
                print("\n[3/3] Extraction complete!")
                print(f"✅ Extracted {len(frames)} unique frames")
                print(f"📊 Frame extraction rate: {len(frames) / video_duration:.2f} frames/second")
                
                # Show frame list
                print(f"\n📸 Extracted frames:")
                for idx, frame_path in enumerate(frames, 1):
                    print(f"   {idx}. {frame_path.name}")
                
                # Recommendations
                print("\n" + "=" * 70)
                print("💡 NEXT STEPS")
                print("=" * 70)
                print(f"\n1. Review frames: open {output_path}/")
                print(f"2. Check if all editing UI elements were captured")
                print(f"3. Adjust parameters if needed:")
                
                if len(frames) < 5:
                    print(f"   ⚠️  Only {len(frames)} frames - might be TOO STRICT")
                    print(f"   → Try: similarity_threshold={similarity_threshold + 2}")
                    print(f"   → Or: min_frame_interval={min_frame_interval - 0.2}")
                elif len(frames) > 20:
                    print(f"   ⚠️  {len(frames)} frames - might have DUPLICATES")
                    print(f"   → Try: similarity_threshold={max(3, similarity_threshold - 2)}")
                    print(f"   → Or: min_frame_interval={min_frame_interval + 0.3}")
                else:
                    print(f"   ✅ {len(frames)} frames looks good!")
                
                # Show re-run command with adjusted params
                print(f"\n4. To test with different settings:")
                print(f'   python test_pipeline.py "{youtube_url}" \\')
                print(f'       --threshold {similarity_threshold} \\')
                print(f'       --skip-start {skip_start} \\')
                print(f'       --skip-end {skip_end} \\')
                print(f'       --min-interval {min_frame_interval}')
                
                return frames
                
            except ExtractionError as e:
                print(f"\n❌ Frame extraction failed: {e}")
                return None
                
    except DownloadError as e:
        print(f"\n❌ Download failed: {e}")
        return None


def main():
    """Command-line interface for testing."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Test frame extraction pipeline on YouTube shorts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python test_pipeline.py "https://youtube.com/shorts/abc123"
  
  # With custom output directory
  python test_pipeline.py "https://youtube.com/shorts/abc123" -o ./my_frames
  
  # Adjust sensitivity
  python test_pipeline.py "https://youtube.com/shorts/abc123" --threshold 3
  
  # More lenient (keep more frames)
  python test_pipeline.py "https://youtube.com/shorts/abc123" --threshold 8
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
    
    args = parser.parse_args()
    
    # Run pipeline
    frames = test_full_pipeline(
        youtube_url=args.url,
        output_dir=args.output,
        similarity_threshold=args.threshold,
        skip_start=args.skip_start,
        skip_end=args.skip_end,
        min_frame_interval=args.min_interval,
        smart_filtering=not args.no_smart_filter
    )
    
    # Exit code
    sys.exit(0 if frames else 1)


if __name__ == "__main__":
    main()