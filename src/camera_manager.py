"""
Camera Manager for Multi-Camera Surveillance System

Features:
- RTSP stream connection management
- Health monitoring & auto-reconnection
- Multi-threaded camera handling
- Zone-based detection
- Alert management
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import threading
import queue
import time
import logging

from src.inference import PPEDetector
from src.video_processor import VideoProcessor

logger = logging.getLogger(__name__)


# ============================================================================
# CAMERA STREAM HANDLER
# ============================================================================

class CameraStream:
    """
    Handles single camera stream with reconnection logic
    """

    def __init__(self, camera_config: Dict):
        """
        Initialize camera stream

        Args:
            camera_config: Camera configuration dictionary
        """
        self.config = camera_config
        self.camera_id = camera_config['id']
        self.name = camera_config['name']
        self.rtsp_url = camera_config['rtsp_url']

        self.cap = None
        self.is_running = False
        self.frame_queue = queue.Queue(maxsize=30)
        self.last_frame_time = None
        self.reconnect_attempts = 0
        self.max_reconnect_attempts = 5

        logger.info(f"Initialized camera stream: {self.name} ({self.camera_id})")

    def connect(self) -> bool:
        """
        Connect to camera stream

        Returns:
            True if connection successful
        """
        try:
            logger.info(f"Connecting to {self.name}...")

            # Handle webcam (string "0", "1") vs RTSP URL
            source = self.rtsp_url
            if source.isdigit():
                source = int(source)

            self.cap = cv2.VideoCapture(source)

            if not self.cap.isOpened():
                logger.error(f"Failed to open camera: {self.name}")
                return False

            # Test read
            ret, frame = self.cap.read()
            if not ret:
                logger.error(f"Failed to read from camera: {self.name}")
                self.cap.release()
                return False

            logger.info(f"✓ Connected to {self.name}")
            logger.info(f"  Resolution: {frame.shape[1]}x{frame.shape[0]}")

            self.reconnect_attempts = 0
            return True

        except Exception as e:
            logger.error(f"Connection error for {self.name}: {e}")
            return False

    def start(self):
        """Start reading frames in background thread"""
        if self.is_running:
            logger.warning(f"Camera {self.name} already running")
            return

        if not self.connect():
            logger.error(f"Cannot start camera {self.name} - connection failed")
            return

        self.is_running = True
        self.thread = threading.Thread(target=self._read_frames, daemon=True)
        self.thread.start()
        logger.info(f"Started reading frames from {self.name}")

    def _read_frames(self):
        """Background thread to continuously read frames"""
        while self.is_running:
            if self.cap is None or not self.cap.isOpened():
                # Try reconnecting
                logger.warning(f"Camera {self.name} disconnected. Attempting reconnect...")
                time.sleep(5)

                if self.reconnect_attempts < self.max_reconnect_attempts:
                    self.reconnect_attempts += 1
                    if self.connect():
                        continue
                else:
                    logger.error(f"Max reconnect attempts reached for {self.name}")
                    self.is_running = False
                    break

            ret, frame = self.cap.read()

            if not ret:
                logger.warning(f"Failed to read frame from {self.name}")
                self.cap.release()
                self.cap = None
                continue

            # Put frame in queue (drop old frames if queue full)
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

            try:
                self.frame_queue.put((datetime.now(), frame), block=False)
                self.last_frame_time = datetime.now()
            except queue.Full:
                pass

            # Small delay to prevent overwhelming
            time.sleep(0.01)

    def get_frame(self, timeout: float = 1.0) -> Optional[Tuple[datetime, np.ndarray]]:
        """
        Get latest frame from queue

        Args:
            timeout: Timeout in seconds

        Returns:
            Tuple of (timestamp, frame) or None
        """
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def is_healthy(self) -> bool:
        """Check if camera is healthy (received frame recently)"""
        if self.last_frame_time is None:
            return False

        time_since_last_frame = (datetime.now() - self.last_frame_time).total_seconds()
        return time_since_last_frame < 5.0  # Consider unhealthy if no frame in 5 seconds

    def stop(self):
        """Stop reading frames"""
        self.is_running = False
        if hasattr(self, 'thread'):
            self.thread.join(timeout=5)

        if self.cap is not None:
            self.cap.release()

        logger.info(f"Stopped camera {self.name}")


# ============================================================================
# MULTI-CAMERA MANAGER
# ============================================================================

class CameraManager:
    """
    Manages multiple camera streams
    """

    def __init__(self, config_path: str, model_path: str):
        """
        Initialize camera manager

        Args:
            config_path: Path to camera configuration JSON
            model_path: Path to trained model
        """
        logger.info("=" * 60)
        logger.info("Initializing Camera Manager")
        logger.info("=" * 60)

        # Load configuration
        with open(config_path) as f:
            self.config = json.load(f)

        # Initialize detector
        self.detector = PPEDetector(model_path, conf_threshold=0.5)

        # Initialize cameras
        self.cameras: Dict[str, CameraStream] = {}
        self.camera_processors: Dict[str, threading.Thread] = {}

        for cam_config in self.config['cameras']:
            if cam_config.get('enabled', True):
                camera = CameraStream(cam_config)
                self.cameras[cam_config['id']] = camera

        logger.info(f"Loaded {len(self.cameras)} camera configurations")

        # Alert tracking
        self.recent_alerts = {}

        # Statistics
        self.stats = {cam_id: {
            'frames_processed': 0,
            'violations_detected': 0,
            'last_update': datetime.now()
        } for cam_id in self.cameras.keys()}

    def start_all(self):
        """Start all cameras"""
        logger.info("Starting all cameras...")

        for cam_id, camera in self.cameras.items():
            camera.start()

            # Start processing thread for each camera
            processor_thread = threading.Thread(
                target=self._process_camera,
                args=(cam_id,),
                daemon=True
            )
            processor_thread.start()
            self.camera_processors[cam_id] = processor_thread

        logger.info(f"✓ All cameras started")

    def _process_camera(self, cam_id: str):
        """
        Process frames from a single camera (runs in thread)

        Args:
            cam_id: Camera ID to process
        """
        camera = self.cameras[cam_id]
        cam_config = self._get_camera_config(cam_id)

        logger.info(f"Started processing thread for {camera.name}")

        while camera.is_running:
            # Get frame
            frame_data = camera.get_frame(timeout=2.0)

            if frame_data is None:
                continue

            timestamp, frame = frame_data

            # Run detection
            detections = self.detector.detect(frame)
            compliance = self.detector.check_compliance(detections)

            # Update statistics
            self.stats[cam_id]['frames_processed'] += 1
            self.stats[cam_id]['last_update'] = datetime.now()

            # Check zones (if defined)
            if cam_config.get('detection_zones'):
                zone_violations = self._check_zones(
                    detections,
                    cam_config['detection_zones']
                )

            # Handle violations
            if not compliance['is_compliant']:
                self.stats[cam_id]['violations_detected'] += 1

                # Check if should alert
                if self._should_alert(cam_id, cam_config, compliance):
                    self._trigger_alert(cam_id, camera.name, compliance, frame)

            # Optional: Save to disk, send to database, etc.
            # This is where you'd add recording logic

        logger.info(f"Stopped processing thread for {camera.name}")

    def _check_zones(self, detections: List[Dict], zones: List[Dict]) -> List[Dict]:
        """
        Check if detections are within defined zones

        Args:
            detections: List of detections
            zones: List of zone definitions

        Returns:
            List of zone violations
        """
        violations = []

        for zone in zones:
            zone_polygon = np.array(zone['coordinates'])
            required_ppe = set(zone['required_ppe'])

            # Check each person detection
            for det in detections:
                if det['class'] == 'person':
                    # Get person center point
                    bbox = det['bbox']
                    center_x = (bbox[0] + bbox[2]) / 2
                    center_y = (bbox[1] + bbox[3]) / 2
                    point = np.array([center_x, center_y])

                    # Check if point is in polygon
                    if cv2.pointPolygonTest(zone_polygon, tuple(point), False) >= 0:
                        # Person is in zone - check PPE
                        detected_ppe = {d['class'] for d in detections}
                        missing = required_ppe - detected_ppe

                        if missing:
                            violations.append({
                                'zone': zone['name'],
                                'person_location': [center_x, center_y],
                                'missing_ppe': list(missing)
                            })

        return violations

    def _should_alert(self, cam_id: str, cam_config: Dict, compliance: Dict) -> bool:
        """
        Determine if alert should be triggered

        Args:
            cam_id: Camera ID
            cam_config: Camera configuration
            compliance: Compliance dictionary

        Returns:
            True if should alert
        """
        alert_settings = cam_config.get('alert_settings', {})

        if not alert_settings.get('enabled', False):
            return False

        # Check severity threshold
        severity = self._calculate_severity(compliance)
        alert_severities = alert_settings.get('alert_on_severity', ['HIGH', 'CRITICAL'])

        if severity not in alert_severities:
            return False

        # Check cooldown
        cooldown = alert_settings.get('cooldown_seconds', 30)
        last_alert_time = self.recent_alerts.get(cam_id)

        if last_alert_time:
            time_since_last = (datetime.now() - last_alert_time).total_seconds()
            if time_since_last < cooldown:
                return False

        return True

    def _trigger_alert(self, cam_id: str, cam_name: str, compliance: Dict, frame: np.ndarray):
        """
        Trigger an alert for violation

        Args:
            cam_id: Camera ID
            cam_name: Camera name
            compliance: Compliance dictionary
            frame: Frame with violation
        """
        severity = self._calculate_severity(compliance)

        alert = {
            'timestamp': datetime.now().isoformat(),
            'camera_id': cam_id,
            'camera_name': cam_name,
            'severity': severity,
            'persons': compliance['total_persons'],
            'missing_ppe': compliance['missing_ppe']
        }

        logger.warning(f"ALERT [{severity}] - {cam_name}: {', '.join(compliance['missing_ppe'])} missing")

        # Save alert frame
        alert_dir = Path('../outputs/alerts')
        alert_dir.mkdir(parents=True, exist_ok=True)

        alert_filename = f"{cam_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        alert_path = alert_dir / alert_filename

        # Draw annotations and save
        annotated = self.detector.draw_detections(frame, [], compliance)
        cv2.imwrite(str(alert_path), annotated)

        alert['image_path'] = str(alert_path)

        # Save alert to JSON log
        alert_log_path = alert_dir / f"alerts_{datetime.now().strftime('%Y%m%d')}.json"

        alerts = []
        if alert_log_path.exists():
            with open(alert_log_path) as f:
                alerts = json.load(f)

        alerts.append(alert)

        with open(alert_log_path, 'w') as f:
            json.dump(alerts, f, indent=2)

        # Update recent alerts
        self.recent_alerts[cam_id] = datetime.now()

        # Here you would add:
        # - SMS/Email notification
        # - Webhook to external system
        # - Database logging
        # - Real-time dashboard update

    def _calculate_severity(self, compliance: Dict) -> str:
        """Calculate violation severity"""
        missing_count = len(compliance['missing_ppe'])

        if 'helmet' in compliance['missing_ppe']:
            return "CRITICAL"

        if missing_count >= 2:
            return "HIGH"

        if missing_count == 1:
            return "MEDIUM"

        return "LOW"

    def _get_camera_config(self, cam_id: str) -> Dict:
        """Get configuration for specific camera"""
        for cam_config in self.config['cameras']:
            if cam_config['id'] == cam_id:
                return cam_config
        return {}

    def get_status(self) -> Dict:
        """
        Get system status

        Returns:
            Status dictionary with all camera states
        """
        status = {
            'timestamp': datetime.now().isoformat(),
            'cameras': {}
        }

        for cam_id, camera in self.cameras.items():
            cam_stats = self.stats[cam_id]

            status['cameras'][cam_id] = {
                'name': camera.name,
                'healthy': camera.is_healthy(),
                'running': camera.is_running,
                'frames_processed': cam_stats['frames_processed'],
                'violations_detected': cam_stats['violations_detected'],
                'last_update': cam_stats['last_update'].isoformat()
            }

        return status

    def stop_all(self):
        """Stop all cameras"""
        logger.info("Stopping all cameras...")

        for camera in self.cameras.values():
            camera.stop()

        logger.info("✓ All cameras stopped")


# ============================================================================
# MAIN (Testing)
# ============================================================================

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    print("=" * 60)
    print("MULTI-CAMERA SURVEILLANCE SYSTEM")
    print("=" * 60)

    # Initialize
    manager = CameraManager(
        config_path='../config/camera_config.json',
        model_path='../models/production/best.pt'
    )

    # Start all cameras
    manager.start_all()

    print("\nSystem running. Press Ctrl+C to stop...")
    print("Monitoring cameras...")

    try:
        while True:
            time.sleep(10)

            # Print status every 10 seconds
            status = manager.get_status()
            print(f"\n[{status['timestamp']}]")

            for cam_id, cam_status in status['cameras'].items():
                health_icon = "✓" if cam_status['healthy'] else "✗"
                print(f"  {health_icon} {cam_status['name']}")
                print(f"     Frames: {cam_status['frames_processed']}, "
                      f"Violations: {cam_status['violations_detected']}")

    except KeyboardInterrupt:
        print("\n\nShutting down...")
        manager.stop_all()
        print("✓ System stopped")