"""
Nepal Traffic AI System - Utility: Video Format Converter
Handles MOV, AVI, MKV, WebM → MP4 conversion for compatibility
"""

import os
import sys
from pathlib import Path
import subprocess
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Supported input formats
SUPPORTED_INPUT = ['.mov', '.avi', '.mkv', '.webm', '.flv', '.wmv', '.3gp', '.m4v']
SUPPORTED_OUTPUT = '.mp4'


def check_ffmpeg() -> bool:
    """Check if ffmpeg is installed"""
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        logger.info("✅ ffmpeg found")
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        logger.error("❌ ffmpeg not installed")
        logger.info("Install with:")
        logger.info("  Windows: choco install ffmpeg")
        logger.info("  macOS: brew install ffmpeg")
        logger.info("  Linux: sudo apt-get install ffmpeg")
        return False


def convert_video(input_path: str, output_path: Optional[str] = None, bitrate: str = '5000k') -> bool:
    """
    Convert video to MP4 format
    
    Args:
        input_path: Path to input video
        output_path: Path to output video (optional, auto-generated if None)
        bitrate: Output bitrate (default: 5000k for ~2-3 hrs/GB)
    
    Returns:
        True if successful, False otherwise
    """
    input_path = Path(input_path)
    
    if not input_path.exists():
        logger.error(f"❌ File not found: {input_path}")
        return False
    
    input_ext = input_path.suffix.lower()
    
    if input_ext not in SUPPORTED_INPUT:
        logger.error(f"❌ Format not supported: {input_ext}")
        logger.info(f"Supported: {', '.join(SUPPORTED_INPUT)}")
        return False
    
    # Generate output path if not provided
    if output_path is None:
        output_path = input_path.parent / f"{input_path.stem}_converted.mp4"
    else:
        output_path = Path(output_path)
    
    if output_path.exists():
        logger.warning(f"⚠️  Output file exists, will overwrite: {output_path}")
    
    logger.info(f"📹 Converting video...")
    logger.info(f"   Input: {input_path} ({input_path.stat().st_size / (1024**3):.2f} GB)")
    logger.info(f"   Output: {output_path}")
    logger.info(f"   Bitrate: {bitrate}")
    
    try:
        # FFmpeg command for MP4 conversion
        cmd = [
            'ffmpeg',
            '-i', str(input_path),
            '-c:v', 'h264',           # Video codec: H.264
            '-preset', 'medium',       # Speed (ultrafast, superfast, veryfast, faster, fast, medium, slow, slower, veryslow)
            '-b:v', bitrate,           # Video bitrate
            '-c:a', 'aac',             # Audio codec: AAC
            '-b:a', '128k',            # Audio bitrate
            '-movflags', '+faststart', # Enable streaming (move moov atom to start)
            '-y',                      # Overwrite output file
            str(output_path)
        ]
        
        logger.info(f"\nRunning: ffmpeg -i [input] -c:v h264 -preset medium -b:v {bitrate} -c:a aac [output]")
        logger.info("\nThis may take several minutes depending on video length...\n")
        
        subprocess.run(cmd, check=True, text=True)
        
        logger.info(f"✅ Conversion completed!")
        output_size = output_path.stat().st_size / (1024**3)
        logger.info(f"   Output size: {output_size:.2f} GB")
        
        # Calculate compression ratio
        input_size = input_path.stat().st_size / (1024**3)
        ratio = (1 - output_size / input_size) * 100
        logger.info(f"   Compression: {ratio:.1f}%")
        
        return True
    
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Conversion failed: {e}")
        return False
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return False


def batch_convert(input_dir: str, output_dir: Optional[str] = None) -> int:
    """
    Convert all supported videos in a directory to MP4
    
    Args:
        input_dir: Directory containing videos
        output_dir: Output directory (optional, same as input if None)
    
    Returns:
        Number of successful conversions
    """
    input_dir = Path(input_dir)
    
    if not input_dir.is_dir():
        logger.error(f"❌ Directory not found: {input_dir}")
        return 0
    
    if output_dir is None:
        output_dir = input_dir
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all video files
    videos = []
    for ext in SUPPORTED_INPUT:
        videos.extend(input_dir.glob(f"*{ext}"))
    
    if not videos:
        logger.info(f"No videos found in {input_dir}")
        return 0
    
    logger.info(f"Found {len(videos)} video(s) to convert\n")
    
    success_count = 0
    for i, video in enumerate(videos, 1):
        logger.info(f"[{i}/{len(videos)}] Converting: {video.name}")
        
        output_path = output_dir / f"{video.stem}.mp4"
        
        if convert_video(str(video), str(output_path)):
            success_count += 1
        
        logger.info("")
    
    logger.info(f"✅ Conversion complete: {success_count}/{len(videos)} successful")
    return success_count


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Convert video files to MP4 format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Convert single file
  python video_converter.py -i input/traffic.mov -o input/traffic.mp4
  
  # Batch convert all videos in folder
  python video_converter.py --batch input/ -o input/
  
  # Lower bitrate (faster conversion, smaller file)
  python video_converter.py -i input/video.mov --bitrate 2000k
        '''
    )
    
    parser.add_argument('-i', '--input', help='Input video file')
    parser.add_argument('-o', '--output', help='Output video file')
    parser.add_argument('--batch', help='Batch convert all videos in directory')
    parser.add_argument('--bitrate', default='5000k',
                       help='Output bitrate (default: 5000k)')
    
    args = parser.parse_args()
    
    # Check ffmpeg
    if not check_ffmpeg():
        sys.exit(1)
    
    # Batch mode
    if args.batch:
        batch_convert(args.batch, args.output)
    # Single file mode
    elif args.input:
        if convert_video(args.input, args.output, args.bitrate):
            sys.exit(0)
        else:
            sys.exit(1)
    else:
        parser.print_help()
        sys.exit(1)
