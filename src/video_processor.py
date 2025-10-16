"""
Video Processing Module for PPE Detection
Handles both pre-recorded videos and real-time streams

Features:
- Batch video processing
- Real-time stream processing
- Frame-by-frame detection
- Violation tracking
- Progress visualization
- Robust, path-safe saving of outputs (videos, frames, JSON report)
"""

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import time
import json
from typing import List, Dict, Optional
from tqdm import tqdm
import logging
import os
import sys

# Ensure import works both when running as script and as module (uvicorn/src import style)
try:
    from src.inference import PPEDetector
except Exception:
    from inference import PPEDetector  # fallback for direct runs

# Setup logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    # Basic console handler if not configured by outer app
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    ch.setFormatter(formatter)
    logger.addHandler(ch)
logger.setLevel(logging.INFO)


class VideoProcessor:
    """
    Main class for video processing
    """

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.5,
        process_every_n_frames: int = 1,
        output_video: bool = True,
        save_violations: bool = True,
        base_dir: Optional[str] = None,
    ):
        """
        Initialize video processor

        Args:
            model_path: Path to trained model
            conf_threshold: Detection confidence threshold
            process_every_n_frames: Process every Nth frame (1=all frames, 2=every other frame)
            output_video: Whether to save annotated video
            save_violations: Whether to save violation frames
            base_dir: Project root (used to resolve relative output paths). If None, auto-detected.
        """
        # Determine project root base dir (one level up from this file if not provided)
        if base_dir is None:
            inferred = Path(__file__).resolve().parents[1]  # project root (same logic as src package)
            self.base_dir = Path(inferred)
        else:
            self.base_dir = Path(base_dir).resolve()

        logger.info("Initializing VideoProcessor (base_dir=%s)...", str(self.base_dir))

        # Expand model path relative to base_dir if it's a relative path
        model_path_obj = Path(model_path)
        if not model_path_obj.is_absolute():
            model_path_obj = self.base_dir / model_path_obj

        if not model_path_obj.exists():
            raise FileNotFoundError(f"Model weights not found at: {model_path_obj}")

        self.detector = PPEDetector(str(model_path_obj), conf_threshold)
        self.process_every_n_frames = max(1, int(process_every_n_frames))
        self.output_video = output_video
        self.save_violations = save_violations

        # Statistics
        self.total_frames = 0
        self.processed_frames = 0
        self.violations_detected = 0
        self.processing_time = 0.0

        logger.info("✓ VideoProcessor initialized")
        logger.info("  - process_every_n_frames: %d", self.process_every_n_frames)
        logger.info("  - output_video: %s", self.output_video)
        logger.info("  - save_violations: %s", self.save_violations)

    def _ensure_output_dirs(self, output_dir: Path):
        """Create output dirs (videos, violations)"""
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "violations").mkdir(parents=True, exist_ok=True)

    def process_video(
        self,
        video_path: str,
        output_dir: str = "outputs/videos",
        violation_threshold: int = 1,
        max_violation_frames_saved: int = 200,
    ) -> Dict:
        """
        Process pre-recorded video file

        Args:
            video_path: Path to input video (absolute or relative to project root)
            output_dir: Directory to save outputs (relative to project root by default)
            violation_threshold: Minimum contiguous frames to count as a violation
            max_violation_frames_saved: Max violation frames to save to disk

        Returns:
            Processing results dictionary
        """
        logger.info("=" * 60)
        logger.info("Processing video: %s", video_path)
        logger.info("=" * 60)

        # Resolve paths
        video_path_obj = Path(video_path)
        if not video_path_obj.is_absolute():
            video_path_obj = self.base_dir / video_path_obj
        if not video_path_obj.exists():
            raise FileNotFoundError(f"Input video not found: {video_path_obj}")

        output_dir_obj = Path(output_dir)
        if not output_dir_obj.is_absolute():
            output_dir_obj = self.base_dir / output_dir_obj

        # Ensure directories
        self._ensure_output_dirs(output_dir_obj)

        # Open video
        cap = cv2.VideoCapture(str(video_path_obj))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path_obj}")

        # Video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        duration = total_frames / fps if fps > 0 else 0.0

        logger.info("Video properties: %dx%d @ %d FPS, frames=%d, duration=%.2f s",
                    width, height, fps, total_frames, duration)

        # Setup writer if requested
        video_writer = None
        output_video_path = None
        if self.output_video:
            video_name = video_path_obj.stem
            output_video_path = output_dir_obj / f"{video_name}_processed.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            try:
                video_writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
                if not video_writer.isOpened():
                    logger.warning("VideoWriter could not be opened for path: %s", output_video_path)
                    video_writer = None
                else:
                    logger.info("Output video will be saved to: %s", output_video_path)
            except Exception as e:
                logger.exception("Failed to create VideoWriter: %s", e)
                video_writer = None

        # Violation tracking
        violations: List[Dict] = []
        violation_frames_paths: List[str] = []
        current_violation: Optional[Dict] = None

        start_time = time.time()
        frame_count = 0
        pbar = tqdm(total=total_frames or None, desc="Processing", unit="frame")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                self.total_frames = frame_count

                # Default annotated_frame = frame (in case detection skipped)
                annotated_frame = frame

                if (frame_count % self.process_every_n_frames) == 0:
                    # Process this frame
                    try:
                        detections = self.detector.detect(frame)
                        compliance = self.detector.check_compliance(detections)
                        annotated_frame = self.detector.draw_detections(frame, detections, compliance)
                    except Exception as e:
                        # Don't crash on single-frame inference errors
                        logger.exception("Inference error on frame %d: %s", frame_count, e)
                        detections = []
                        compliance = {
                            'total_persons': 0, 'helmets_detected': 0, 'vests_detected': 0,
                            'masks_detected': 0, 'goggles_detected': 0, 'gloves_detected': 0,
                            'is_compliant': True, 'missing_ppe': []
                        }

                    self.processed_frames += 1

                    # Track violations
                    if not compliance.get('is_compliant', True):
                        timestamp = frame_count / fps
                        violation_info = {
                            'frame': frame_count,
                            'timestamp': timestamp,
                            'time_formatted': str(timedelta(seconds=int(timestamp))),
                            'persons': int(compliance.get('total_persons', 0)),
                            'helmets': int(compliance.get('helmets_detected', 0)),
                            'vests': int(compliance.get('vests_detected', 0)),
                            'missing_ppe': compliance.get('missing_ppe', []),
                            'severity': self._calculate_severity(compliance)
                        }

                        if current_violation is None:
                            current_violation = {
                                'start_frame': frame_count,
                                'start_time': timestamp,
                                'frames': [violation_info]
                            }
                        else:
                            current_violation['frames'].append(violation_info)

                        # Save violation frame if allowed and not exceeded
                        if self.save_violations and len(violation_frames_paths) < max_violation_frames_saved:
                            viol_dir = output_dir_obj / "violations"
                            viol_dir.mkdir(parents=True, exist_ok=True)
                            viol_frame_name = f"violation_frame_{frame_count}.jpg"
                            viol_frame_path = viol_dir / viol_frame_name
                            try:
                                success = cv2.imwrite(str(viol_frame_path), annotated_frame)
                                if success:
                                    violation_frames_paths.append(str(viol_frame_path))
                                else:
                                    logger.warning("cv2.imwrite returned False when saving: %s", viol_frame_path)
                            except Exception as e:
                                logger.exception("Failed to save violation frame %s : %s", viol_frame_path, e)
                    else:
                        # If we were in a violation, close it
                        if current_violation is not None:
                            if len(current_violation['frames']) >= violation_threshold:
                                current_violation['end_frame'] = frame_count
                                current_violation['end_time'] = frame_count / fps
                                current_violation['duration'] = current_violation['end_time'] - current_violation['start_time']
                                violations.append(current_violation)
                                self.violations_detected += 1
                            current_violation = None

                # write annotated frame if writer available
                if video_writer is not None:
                    try:
                        video_writer.write(annotated_frame)
                    except Exception:
                        logger.exception("Failed writing frame %d to output video", frame_count)

                # update progress
                pbar.update(1)

        finally:
            # Cleanup capture/writer and progress bar in all cases
            pbar.close()
            cap.release()
            if video_writer is not None:
                try:
                    video_writer.release()
                except Exception:
                    logger.exception("Failed releasing VideoWriter")

        # At file end, close any ongoing violation
        if current_violation is not None:
            if len(current_violation['frames']) >= violation_threshold:
                current_violation['end_frame'] = frame_count
                current_violation['end_time'] = frame_count / fps
                current_violation['duration'] = current_violation['end_time'] - current_violation['start_time']
                violations.append(current_violation)
                self.violations_detected += 1
            current_violation = None

        processing_time = time.time() - start_time
        self.processing_time = processing_time

        # Generate report
        report = self._generate_report(str(video_path_obj), violations, processing_time, fps, total_frames)

        # Save report safely using UTF-8
        report_path = output_dir_obj / f"{video_path_obj.stem}_report.json"
        try:
            with open(report_path, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False)
            logger.info("Report saved to: %s", report_path)
        except Exception as e:
            logger.exception("Failed saving report to %s : %s", report_path, e)

        # Log summary
        logger.info("=" * 60)
        logger.info("PROCESSING COMPLETE")
        logger.info("=" * 60)
        logger.info("Total frames: %d", total_frames)
        logger.info("Processed frames: %d", self.processed_frames)
        logger.info("Violations detected: %d", len(violations))
        logger.info("Processing time: %.2fs", processing_time)
        logger.info("Average FPS: %.2f", (total_frames / processing_time) if processing_time > 0 else 0.0)
        logger.info("Output dir: %s", output_dir_obj)

        # Attach saved paths to report for convenience
        report['_internal'] = {
            'report_path': str(report_path),
            'output_video_path': str(output_video_path) if output_video_path is not None else None,
            'violation_frames': violation_frames_paths
        }

        return report

    def process_stream(
        self,
        stream_source: str = "0",
        display: bool = True,
        record: bool = False,
        output_path: str = "outputs/stream_recording.mp4",
    ):
        """
        Process real-time video stream

        Args:
            stream_source: Camera index (0, 1) or RTSP URL
            display: Whether to display video window
            record: Whether to record the stream
            output_path: Path to save recording (relative to project root by default)

        Returns:
            None (runs until user stops)
        """
        logger.info("=" * 60)
        logger.info("Starting Real-Time Stream Processing")
        logger.info("=" * 60)

        # Resolve stream source and output path
        if stream_source.isdigit():
            cam_index = int(stream_source)
            cap = cv2.VideoCapture(cam_index)
            logger.info("Opening camera index %d", cam_index)
        else:
            cap = cv2.VideoCapture(stream_source)
            logger.info("Opening stream: %s", stream_source)

        if not cap.isOpened():
            raise ValueError(f"Could not open stream: {stream_source}")

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        # Prepare recording path if requested
        video_writer = None
        if record:
            out_path_obj = Path(output_path)
            if not out_path_obj.is_absolute():
                out_path_obj = self.base_dir / out_path_obj
            out_path_obj.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(str(out_path_obj), fourcc, fps, (width, height))
            logger.info("Recording stream to: %s", out_path_obj)

        frame_times = []
        violation_count = 0
        frame_count = 0

        try:
            while True:
                start_time = time.time()
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Failed to read frame from stream")
                    break

                frame_count += 1

                # Detection
                try:
                    detections = self.detector.detect(frame)
                    compliance = self.detector.check_compliance(detections)
                    annotated_frame = self.detector.draw_detections(frame, detections, compliance)
                except Exception as e:
                    logger.exception("Detection error on stream frame %d: %s", frame_count, e)
                    annotated_frame = frame
                    compliance = {'is_compliant': True, 'total_persons': 0, 'helmets_detected': 0, 'vests_detected': 0, 'missing_ppe': []}

                if not compliance.get('is_compliant', True):
                    violation_count += 1
                    logger.warning("Frame %d: Violation - missing: %s", frame_count, ", ".join(compliance.get('missing_ppe', [])))

                # FPS smoothing
                inference_time = time.time() - start_time
                frame_times.append(inference_time)
                if len(frame_times) > 30:
                    frame_times.pop(0)
                current_fps = 1 / np.mean(frame_times) if frame_times else 0.0

                # Overlay
                cv2.putText(annotated_frame, f"FPS: {current_fps:.1f}", (width - 120, height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Violations: {violation_count}", (10, height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                if video_writer is not None:
                    try:
                        video_writer.write(annotated_frame)
                    except Exception:
                        logger.exception("Failed to write frame to recording")

                if display:
                    cv2.imshow("PPE Detection - Live Stream", annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        logger.info("User requested quit")
                        break
                    elif key == ord("s"):
                        # Save snapshot
                        snap_dir = self.base_dir / "outputs"
                        snap_dir.mkdir(parents=True, exist_ok=True)
                        snap_path = snap_dir / f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                        try:
                            cv2.imwrite(str(snap_path), annotated_frame)
                            logger.info("Saved snapshot: %s", snap_path)
                        except Exception:
                            logger.exception("Failed to save snapshot")

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            cap.release()
            if video_writer is not None:
                try:
                    video_writer.release()
                except Exception:
                    logger.exception("Failed releasing stream VideoWriter")
            if display:
                cv2.destroyAllWindows()

            logger.info("Stream stopped. Frames: %d, Violations: %d", frame_count, violation_count)
            if frame_times:
                logger.info("Average FPS: %.2f", 1 / np.mean(frame_times))

    # -------------------------
    # Helpers
    # -------------------------
    def _calculate_severity(self, compliance: Dict) -> str:
        missing_count = len(compliance.get('missing_ppe', []))
        person_count = int(compliance.get('total_persons', 0))

        if 'helmet' in compliance.get('missing_ppe', []):
            return "CRITICAL"
        if person_count > 1 and missing_count >= 2:
            return "HIGH"
        if missing_count == 1:
            return "MEDIUM"
        return "LOW"

    def _generate_report(
        self,
        video_path: str,
        violations: List[Dict],
        processing_time: float,
        fps: int,
        total_frames: int
    ) -> Dict:
        report = {
            "video_info": {
                "path": video_path,
                "filename": Path(video_path).name,
                "fps": fps,
                "total_frames": total_frames,
                "duration_seconds": total_frames / fps if fps > 0 else 0
            },
            "processing_info": {
                "processed_at": datetime.now().isoformat(),
                "processing_time_seconds": processing_time,
                "average_fps": (total_frames / processing_time) if processing_time > 0 else 0,
                "frames_processed": self.processed_frames,
            },
            "violations": {
                "total_violations": len(violations),
                "violations_by_severity": self._count_by_severity(violations),
                "total_violation_duration": sum(v.get("duration", 0) for v in violations),
                "details": violations,
            },
            "compliance_summary": {
                "compliant_percentage": (
                    (total_frames - sum(len(v["frames"]) for v in violations)) / total_frames * 100
                    if total_frames > 0 else 0
                ),
                "violation_frames": sum(len(v["frames"]) for v in violations),
            }
        }
        return report

    def _count_by_severity(self, violations: List[Dict]) -> Dict:
        severity_count = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        for v in violations:
            if v.get("frames"):
                severity = v["frames"][0].get("severity", "MEDIUM")
                severity_count[severity] = severity_count.get(severity, 0) + 1
        return severity_count


# ---------------------------------------------------------------------------
# CLI / test harness
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("VIDEO PROCESSOR TEST")
    print("=" * 60)
    print("\nUsage:")
    print("  python src/video_processor.py video <path_to_video>")
    print("  python src/video_processor.py stream [camera_index]")
    print("=" * 60)

    if len(sys.argv) < 2:
        print("\nNo arguments provided. Exiting.")
        sys.exit(0)

    mode = sys.argv[1].lower()

    processor = VideoProcessor(
        model_path="models/production/best.pt",
        conf_threshold=0.5,
        process_every_n_frames=1,
        output_video=True,
        save_violations=True,
    )

    if mode == "video":
        if len(sys.argv) < 3:
            print("Error: Please provide video path")
            sys.exit(1)
        video_path = sys.argv[2]
        print(f"\nProcessing video: {video_path}\n")
        report = processor.process_video(video_path)
        print("\n✓ Video processing complete!")
        print(f"✓ Report saved: {report.get('_internal', {}).get('report_path')}")
    elif mode == "stream":
        camera_index = sys.argv[2] if len(sys.argv) > 2 else "0"
        print(f"\nStarting stream from camera {camera_index}\n")
        processor.process_stream(stream_source=camera_index, display=True, record=False)
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(1)
