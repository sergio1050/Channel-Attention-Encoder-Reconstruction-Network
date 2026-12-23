# CAER-Net: Dual-Objective Traffic Scene Analysis

Official code structure, visual assets, and reproducibility notes for **CAER-Net** (*Channel Attention Encoder-Reconstruction Network*), a multi-task deep learning framework for traffic scene classification and anomaly awareness on **TrafficNet** (`dense_traffic`, `sparse_traffic`, `accident`, `fire`).

## Architecture & Workflow
![CAER-Net Architecture](assets/architecture.jpg)
![Pipeline Workflow](assets/workflow.jpg)

## Highlights
- **Backbone & Attention:** Pretrained InceptionV3 (`Mixed_7c`) paired with channel attention (average + max pooling) and a `2048 -> 512 -> 2048` feature-reconstruction autoencoder branch.
- **Training & Inference:** MixUp augmentation, Adam with cosine annealing, joint loss $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{MSE}}$ ($\alpha = 0.1$), and Test-Time Augmentation (TTA).
- **Explainability:** Grad-CAM visualizations targeting `Mixed_7c`.

## Dataset Overview
![TrafficNet Dataset](assets/trafficnet_dataset.jpg)

## Reported Results (TrafficNet)
| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| ConvNeXt V2 Nano | 78.12% | 78.13% | 78.47% | 78.12% |
| ResNet50 | 93.25% | 93.00% | 93.25% | 93.00% |
| InceptionV3 + Attention | 93.25% | — | — | — |
| **CAER-Net (Proposed)** | **96.14%** | **96.23%** | **96.13%** | **96.15%** |

- **ROC-AUC:** `1.00` on `accident` and `fire`, `0.99` on `dense_traffic` and `sparse_traffic`.

| Accuracy & Loss | Confusion Matrix & ROC |
| :---: | :---: |
| ![Accuracy Curve](assets/accuracy_curve.png) | ![Confusion Matrix](assets/confusion_matrix.png) |
| ![Loss Curve](assets/loss_curve.png) | ![ROC Curve](assets/roc_curve.png) |

## Grad-CAM Explainability
![Grad-CAM Examples](assets/gradcam_examples.jpg)

## Setup
```bash
git clone <your-repo-url>
cd CAER-Net
pip install -r requirements.txt
```

## Usage
```bash
# Training
PYTHONPATH=src python src/train.py --data-dir /path/to/trafficnet --epochs 30 --batch-size 32 --lr 1e-4 --alpha 0.1

# Evaluation (with TTA)
PYTHONPATH=src python src/evaluate.py --data-dir /path/to/trafficnet --checkpoint checkpoints/caer_net_best.pt
```

## Paper & Citation
- Authors: Harshit Mahato, Poonam Moral (BIT Mesra)
- Status: Forthcoming / Springer (update with DOI and BibTeX once published)
