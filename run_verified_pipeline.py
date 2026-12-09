"""
run_verified_pipeline.py

Runs the full detection + ByteTrack + DINOv2 Re-ID + VLM verification pipeline
on a local video and organizes the outputs into separate folders:
  - <output>/evidence_images/   -> VLM-verified target evidence images & keyframes
  - <output>/evidence_video/    -> VLM-verified annotated video (if generated)
"""

import argparse
import os
import shutil
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "ml_pipeline", "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from pipeline.video_processor import VideoProcessor


def organize_outputs(output_dir: str):
    """Separate evidence images and evidence video into dedicated subfolders."""
    images_dir = os.path.join(output_dir, "evidence_images")
    video_dir = os.path.join(output_dir, "evidence_video")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)

    for entry in os.listdir(output_dir):
        if entry in ("evidence_images", "evidence_video"):
            continue
        src_path = os.path.join(output_dir, entry)

        if os.path.isfile(src_path) and entry.lower().endswith("dji4.mp4"):
            shutil.move(src_path, os.path.join(video_dir, entry))
        elif os.path.isdir(src_path):
            dst_path = os.path.join(images_dir, entry)
            if os.path.exists(dst_path):
                shutil.rmtree(dst_path)
            shutil.move(src_path, dst_path)


def main():
    parser = argparse.ArgumentParser(description="Run full VLM-verified detection pipeline.")
    parser.add_argument("--video", type=str, default=os.path.join(ROOT_DIR, ""), help="Path to input video")
    parser.add_argument(
        "--model",
        type=str,
        default=os.path.join(APP_DIR, "downloaded_model", "best.pt"),
        help="Path to YOLO .pt model",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(ROOT_DIR, "verified_outputs"),
        help="Root output directory",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--fps", type=int, default=10, help="Target processing FPS")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional list of classes to detect (e.g. --classes person vehicle)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)
    reid_weights = os.path.join(APP_DIR, "models", "dinov2_vitb14_pretrain.pth")

    processor = VideoProcessor(
        model_path=args.model,
        reid_weights_path=reid_weights,
        confidence=args.conf,
        target_fps=args.fps,
    )

    results = processor.process_video(
        video_path=args.video,
        output_folder=args.output,
        allowed_classes=args.classes,
    )

    organize_outputs(args.output)

    print("\n" + "=" * 70)
    print(f"PIPELINE COMPLETE - Verified Targets: {len(results)}")
    print(f"Evidence Images : {os.path.join(args.output, 'evidence_images')}")
    print(f"Evidence Video  : {os.path.join(args.output, 'evidence_video')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
