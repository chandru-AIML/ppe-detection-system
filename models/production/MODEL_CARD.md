# PPE Detection Model Card

## Model Information
- **Model Name:** yolov8n.pt
- **Framework:** Ultralytics YOLOv8
- **Task:** Object Detection
- **Classes:** glove, goggles, helmet, mask, person, vest
- **Number of Classes:** 6

## Training Details
- **Dataset Size:** 535 images
  - Train: 374
  - Validation: 54
  - Test: 107
- **Training Duration:** 0:00:00.000270
- **Epochs:** 100
- **Batch Size:** 16
- **Image Size:** 640
- **Optimizer:** SGD
- **Learning Rate:** 0.01

## Performance Metrics (Test Set)
- **mAP@0.5:** 0.8326
- **mAP@0.5:0.95:** 0.4450
- **Precision:** 0.8504
- **Recall:** 0.8085

## Per-Class Performance
| Class   |   AP@0.5 |
|:--------|---------:|
| helmet  | 0.937542 |
| person  | 0.928195 |
| vest    | 0.889565 |
| mask    | 0.845552 |
| goggles | 0.729372 |
| glove   | 0.665658 |

## Model Specifications
- **Input Size:** 640x640 pixels
- **Model Size:** 5.97 MB
- **Parameters:** 3,012,018
- **Inference Speed (T4 GPU):** ~80-100 FPS (estimated)

## Training Configuration
```yaml
Epochs: 100
Batch Size: 16
Image Size: 640
Optimizer: SGD
Learning Rate: 0.01
Augmentation: Default + Custom
Early Stopping Patience: 50
```

## Use Cases
- Construction site safety monitoring
- Industrial workplace compliance
- Real-time surveillance camera integration
- Edge device deployment (Jetson Nano, Raspberry Pi)

## Limitations
- Performance may degrade in extreme lighting conditions
- Occlusion can affect detection accuracy
- Requires retraining for additional PPE types

## Training Date
2025-10-15 23:41:38

## W&B Run
https://wandb.ai/chandrukumar57k-terazion/ppe-detection/runs/rqter31j

## Citation
If you use this model, please cite:
```
PPE Detection System using YOLOv8
Trained on: October 2025
Dataset: Roboflow PPE Detection Dataset
```
