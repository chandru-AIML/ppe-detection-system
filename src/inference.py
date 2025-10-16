"""
PPE Detection Inference Module
Purpose: Load model and run detection on images
"""

import os
from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import time


class PPEDetector:
    """
    Main detector class for PPE detection
    """

    def __init__(self, model_path, conf_threshold=0.5):
        """
        Initialize detector

        Args:
            model_path: Path to your trained model (best.pt)
            conf_threshold: Confidence threshold for detections (0-1)
        """
        print(f"[INFO] Loading model from {model_path}...")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

        # Your 6 classes from training
        self.classes = ['glove', 'goggles', 'helmet', 'mask', 'person', 'vest']

        print(f"[INFO] Model loaded successfully!")
        print(f"[INFO] Classes: {self.classes}")

    def detect(self, image):
        """
        Run detection on a single image

        Args:
            image: OpenCV image (numpy array) or path to image

        Returns:
            detections: List of detected objects
        """
        # If image is a path, load it
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))

        if image is None:
            raise ValueError("Input image is None - could not load image.")

        # Run YOLO inference (ultralytics accepts numpy array)
        results = self.model(image, conf=self.conf_threshold, verbose=False)

        # Parse results (pass the results object)
        detections = self._parse_results(results)

        return detections

    def _parse_results(self, results):
        """
        Convert YOLO results to structured format

        Args:
            results: YOLO results object (iterable of result per image)

        Returns:
            List of detection dictionaries with fields:
            - class (str)
            - confidence (float)
            - bbox [x1, y1, x2, y2] (ints when pixel coords available)
        """
        detections = []

        for result in results:
            boxes = getattr(result, "boxes", None)
            # Try to get image size for normalized->pixel conversion
            img_shape = None
            # ultralytics sometimes exposes orig_shape as (h, w) or (h, w, c)
            if hasattr(result, "orig_shape"):
                orig = getattr(result, "orig_shape")
                try:
                    # orig may be tensor or list/tuple
                    if hasattr(orig, "cpu"):
                        orig = orig.cpu().numpy()
                    img_shape = tuple(int(x) for x in orig)
                except Exception:
                    try:
                        img_shape = tuple(int(x) for x in orig)
                    except Exception:
                        img_shape = None

            if boxes is None:
                continue

            for box in boxes:
                # --- class extraction (robust) ---
                cls_val = -1
                cls_attr = getattr(box, "cls", None)
                if cls_attr is None:
                    # some versions expose class as box.cls or box[5]
                    try:
                        b_list = box.tolist()
                        if len(b_list) >= 6:
                            cls_val = int(b_list[5])
                    except Exception:
                        cls_val = -1
                else:
                    try:
                        # Prefer .item() for tensors or numpy scalars
                        if hasattr(cls_attr, "item"):
                            cls_val = int(cls_attr.item())
                        elif hasattr(cls_attr, "cpu"):
                            cls_val = int(cls_attr.cpu().item())
                        else:
                            cls_val = int(cls_attr)
                    except Exception:
                        try:
                            cls_val = int(cls_attr)
                        except Exception:
                            cls_val = -1

                # --- confidence extraction (robust) ---
                conf_val = 0.0
                conf_attr = getattr(box, "conf", None)
                if conf_attr is not None:
                    try:
                        if hasattr(conf_attr, "item"):
                            conf_val = float(conf_attr.item())
                        elif hasattr(conf_attr, "cpu"):
                            conf_val = float(conf_attr.cpu().item())
                        else:
                            conf_val = float(conf_attr)
                    except Exception:
                        try:
                            conf_val = float(conf_attr)
                        except Exception:
                            conf_val = 0.0
                else:
                    # fallback attempt from list
                    try:
                        b_list = box.tolist()
                        # some formats keep confidence at -1 index
                        if len(b_list) > 0:
                            conf_val = float(b_list[-1])
                    except Exception:
                        conf_val = 0.0

                # --- bbox extraction: prefer xyxy; fallback to xywhn (normalized) and convert to xyxy if possible ---
                bbox_xyxy = None
                # Preferred: box.xyxy
                if hasattr(box, "xyxy"):
                    try:
                        v = box.xyxy
                        # ultralytics often stores as a tensor with shape (1,4) or similar
                        if isinstance(v, (list, tuple)):
                            v = v[0] if len(v) == 1 else v
                        if hasattr(v, "cpu"):
                            arr = v.cpu().numpy()
                        else:
                            arr = np.array(v)
                        # ensure shape and take first row if needed
                        if arr.ndim == 2 and arr.shape[0] >= 1:
                            arr = arr[0]
                        bbox_xyxy = [float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])]
                    except Exception:
                        bbox_xyxy = None

                # Fallback: xywhn normalized (xc, yc, w, h) -> convert using image size if available
                if bbox_xyxy is None and hasattr(box, "xywhn"):
                    try:
                        v = box.xywhn
                        if isinstance(v, (list, tuple)):
                            v = v[0] if len(v) == 1 else v
                        if hasattr(v, "cpu"):
                            arr = v.cpu().numpy()
                        else:
                            arr = np.array(v)
                        if arr.ndim == 2 and arr.shape[0] >= 1:
                            arr = arr[0]
                        # arr: [xc, yc, w, h] normalized (0..1)
                        xc, yc, w_norm, h_norm = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
                        if img_shape is not None and len(img_shape) >= 2:
                            img_h, img_w = int(img_shape[0]), int(img_shape[1])
                            w_pixels = w_norm * img_w
                            h_pixels = h_norm * img_h
                            x1 = (xc * img_w) - (w_pixels / 2)
                            y1 = (yc * img_h) - (h_pixels / 2)
                            x2 = x1 + w_pixels
                            y2 = y1 + h_pixels
                            bbox_xyxy = [float(x1), float(y1), float(x2), float(y2)]
                        else:
                            # keep normalized center/wh as fallback list
                            bbox_xyxy = [xc, yc, w_norm, h_norm]
                    except Exception:
                        bbox_xyxy = [0.0, 0.0, 0.0, 0.0]

                # Final fallback: try converting box to list and slice first 4
                if bbox_xyxy is None:
                    try:
                        arr = box.tolist()
                        bbox_xyxy = [float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])]
                    except Exception:
                        bbox_xyxy = [0.0, 0.0, 0.0, 0.0]

                # Convert to ints for pixel coords when they look like pixel values (>1)
                bbox_for_output = bbox_xyxy
                try:
                    # heuristic: if coordinates look >1, assume pixel coords and cast to int
                    if all(isinstance(x, (float, int)) for x in bbox_xyxy) and any(abs(x) > 1.0 for x in bbox_xyxy):
                        bbox_for_output = [int(round(x)) for x in bbox_xyxy[:4]]
                    else:
                        # keep floats (normalized values)
                        bbox_for_output = [float(x) for x in bbox_xyxy[:4]]
                except Exception:
                    bbox_for_output = [int(max(0, float(x))) if i < 4 else x for i, x in enumerate(bbox_xyxy[:4])]

                class_name = self.classes[cls_val] if 0 <= cls_val < len(self.classes) else str(cls_val)

                detection = {
                    'class': class_name,
                    'confidence': conf_val,
                    'bbox': bbox_for_output,  # [x1, y1, x2, y2] (ints if pixel coords)
                }
                detections.append(detection)

        return detections

    def check_compliance(self, detections):
        """
        Check if PPE compliance rules are met

        Basic Logic:
        - Count persons detected
        - Count safety equipment (helmet, vest)
        - Each person should have helmet AND vest
        """
        # Count each class
        persons = [d for d in detections if d['class'] == 'person']
        helmets = [d for d in detections if d['class'] == 'helmet']
        vests = [d for d in detections if d['class'] == 'vest']
        masks = [d for d in detections if d['class'] == 'mask']
        goggles = [d for d in detections if d['class'] == 'goggles']
        gloves = [d for d in detections if d['class'] == 'glove']

        # Basic compliance logic
        num_persons = len(persons)
        is_compliant = (len(helmets) >= num_persons and
                        len(vests) >= num_persons)

        compliance = {
            'total_persons': num_persons,
            'helmets_detected': len(helmets),
            'vests_detected': len(vests),
            'masks_detected': len(masks),
            'goggles_detected': len(goggles),
            'gloves_detected': len(gloves),
            'is_compliant': is_compliant,
            'missing_ppe': []
        }

        # Check what's missing
        if num_persons > 0:
            if len(helmets) < num_persons:
                compliance['missing_ppe'].append('helmet')
            if len(vests) < num_persons:
                compliance['missing_ppe'].append('vest')

        return compliance

    def draw_detections(self, image, detections, compliance):
        """
        Draw bounding boxes and labels on image
        """
        annotated = image.copy()

        # Draw each detection
        for det in detections:
            bbox = det.get('bbox', [0, 0, 0, 0])
            # ensure bbox has 4 values
            if len(bbox) >= 4:
                # if normalized floats (0..1) we might want to scale, but here we expect pixel coords
                x1, y1, x2, y2 = bbox[:4]
                # if floats and small (<=1), avoid casting to 0; keep ints for drawing using image shape
                if all(isinstance(v, (float, np.floating)) and abs(v) <= 1.0 for v in (x1, y1, x2, y2)):
                    # normalized coords: convert using image dims
                    h, w = annotated.shape[:2]
                    x1, y1 = int(round(x1 * w)), int(round(y1 * h))
                    x2, y2 = int(round(x2 * w)), int(round(y2 * h))
                else:
                    x1, y1, x2, y2 = int(round(float(x1))), int(round(float(y1))), int(round(float(x2))), int(round(float(y2)))
            else:
                x1 = y1 = x2 = y2 = 0

            class_name = det['class']
            confidence = det['confidence']

            # Different colors for different classes
            if class_name == 'person':
                box_color = (255, 0, 0)  # Blue for person
            elif class_name in ['helmet', 'vest']:
                box_color = (0, 255, 0)  # Green for safety gear
            else:
                box_color = (0, 165, 255)  # Orange for other PPE

            # Ensure box is within image bounds
            h, w = annotated.shape[:2]
            x1 = max(0, min(w - 1, x1))
            x2 = max(0, min(w - 1, x2))
            y1 = max(0, min(h - 1, y1))
            y2 = max(0, min(h - 1, y2))

            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)

            # keep label inside image
            label_x1 = max(0, x1)
            label_y1 = max(0, y1 - label_size[1] - 8)
            label_x2 = min(w - 1, x1 + label_size[0] + 6)
            label_y2 = max(0, y1)

            # Label background
            cv2.rectangle(annotated,
                          (label_x1, label_y1),
                          (label_x2, label_y2),
                          box_color, -1)

            # Label text
            cv2.putText(annotated, label, (label_x1 + 3, label_y2 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Overall compliance status
        status_text = "✓ COMPLIANT" if compliance['is_compliant'] else "✗ VIOLATION"
        status_color = (0, 255, 0) if compliance['is_compliant'] else (0, 0, 255)

        cv2.putText(annotated, status_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 3)

        # Show counts
        info_text = f"Persons: {compliance['total_persons']} | Helmets: {compliance['helmets_detected']} | Vests: {compliance['vests_detected']}"
        cv2.putText(annotated, info_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return annotated

    def benchmark(self, image, iterations=100):
        """
        Measure inference speed
        """
        print(f"[INFO] Running benchmark with {iterations} iterations...")

        times = []

        for i in range(iterations):
            start = time.time()
            _ = self.detect(image)
            inference_time = time.time() - start
            times.append(inference_time)

            if (i + 1) % 20 == 0:
                print(f"  Progress: {i + 1}/{iterations}")

        times = np.array(times)

        stats = {
            'mean_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'fps': 1 / np.mean(times)
        }

        print(f"\n[BENCHMARK RESULTS]")
        print(f"  Average Time: {stats['mean_time'] * 1000:.2f} ms")
        print(f"  FPS: {stats['fps']:.2f}")
        print(f"  Min Time: {stats['min_time'] * 1000:.2f} ms")
        print(f"  Max Time: {stats['max_time'] * 1000:.2f} ms")

        return stats


# Example usage (when run as script)
if __name__ == "__main__":
    print("=" * 50)
    print("PPE Detection - Basic Test")
    print("=" * 50)

    # Make paths robust relative to project root (one level up from src/)
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    model_path = os.path.join(BASE_DIR, 'models', 'production', 'best.pt')

    # Initialize detector
    detector = PPEDetector(
        model_path=model_path,
        conf_threshold=0.5
    )

    # Load test image (robust path)
    test_image_path = os.path.join(BASE_DIR, 'data', 'test_images', '3.jpg')  # Change this to your image
    print(f"\n[INFO] Loading test image: {test_image_path}")

    image = cv2.imread(test_image_path)

    if image is None:
        print(f"[ERROR] Could not load image from {test_image_path}")
        print("[INFO] Please check the path and try again")
    else:
        print(f"[INFO] Image loaded: {image.shape}")

        # Run detection
        print("\n[INFO] Running detection...")
        detections = detector.detect(image)

        print(f"\n[RESULTS] Found {len(detections)} objects:")
        for i, det in enumerate(detections, 1):
            print(f"  {i}. {det['class']} (confidence: {det['confidence']:.2f})")

        # Check compliance
        compliance = detector.check_compliance(detections)
        print(f"\n[COMPLIANCE CHECK]")
        print(f"  Status: {'✓ COMPLIANT' if compliance['is_compliant'] else '✗ VIOLATION'}")
        print(f"  Persons: {compliance['total_persons']}")
        print(f"  Helmets: {compliance['helmets_detected']}")
        print(f"  Vests: {compliance['vests_detected']}")

        if compliance['missing_ppe']:
            print(f"  Missing PPE: {', '.join(compliance['missing_ppe'])}")

        # Draw and save
        print(f"\n[INFO] Drawing detections...")
        annotated = detector.draw_detections(image, detections, compliance)

        outputs_dir = os.path.join(BASE_DIR, 'outputs')
        os.makedirs(outputs_dir, exist_ok=True)
        output_path = os.path.join(outputs_dir, 'detection_result.jpg')

        cv2.imwrite(output_path, annotated)
        print(f"[INFO] Result saved to: {output_path}")

        # Display (optional - Windows will open image viewer)
        cv2.imshow('PPE Detection', annotated)
        print("\n[INFO] Press any key in the image window to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
