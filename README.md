# Pneumonia Detection from Chest X-Ray Images

A deep learning system for binary classification of chest X-ray images to detect pneumonia using ResNet18 with transfer learning. This project implements advanced data augmentation techniques and model interpretability visualizations.

## Project Overview

This project implements a CNN-based binary classification system to detect pneumonia from pediatric chest X-ray images. The system uses:
- **Model**: ResNet18 with transfer learning (pretrained on ImageNet)
- **Task**: Binary classification (Normal vs Pneumonia)
- **Creative Features**:
  1. **Grad-CAM Visualization**: Model interpretability through attention heatmaps
  2. **Advanced Augmentation & Class Balancing**: MixUp/CutMix augmentation and weighted/focal loss for handling class imbalance

## Dataset

The project uses the **Chest X-Ray Images (Pneumonia)** dataset from Kaggle:
- **Source**: [Kaggle Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Size**: 5,863 JPEG images from pediatric patients (ages 1-5)
- **Classes**: Normal, Pneumonia
- **Structure**: Pre-organized into train/validation/test splits

### Dataset Setup

1. Download the dataset from Kaggle:
   ```bash
   # Option 1: Using Kaggle API
   kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
   unzip chest-xray-pneumonia.zip -d data/
   
   # Option 2: Manual download
   # Visit https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
   # Download and extract to data/chest_xray/
   ```

2. Expected directory structure:
   ```
   data/
     chest_xray/
       train/
         NORMAL/
         PNEUMONIA/
       val/
         NORMAL/
         PNEUMONIA/
       test/
         NORMAL/
         PNEUMONIA/
   ```

## Installation

### Option 1: Local Setup

#### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended) for faster training

#### Setup

1. Clone or download this repository

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Ensure the dataset is downloaded and organized as described above

### Option 2: Google Colab (Recommended for Easy Setup)

**Easiest way to run the project without local environment issues!**

1. Upload your project folder to Google Drive
2. Open the notebook in Google Colab
3. Follow the instructions in `COLAB_SETUP.md`
4. Benefits:
   - No local installation needed
   - Free GPU access
   - Pre-installed PyTorch
   - Easy sharing and collaboration

See `COLAB_SETUP.md` for detailed Colab setup instructions.

## Project Structure

```
.
├── data/                    # Dataset storage
│   └── chest_xray/         # Chest X-ray images
├── models/                 # Model architectures
│   └── resnet_model.py    # ResNet18 model definition
├── utils/                  # Utility modules
│   ├── data_loader.py     # Data loading and preprocessing
│   ├── training.py        # Training pipeline
│   ├── metrics.py         # Evaluation metrics
│   ├── visualization.py   # Plotting functions
│   ├── gradcam.py         # Grad-CAM implementation (Creative Feature 1)
│   └── advanced_augmentation.py  # MixUp/CutMix and loss functions (Creative Feature 2)
├── notebooks/              # Jupyter notebooks
│   └── pneumonia_detection.ipynb  # Main implementation notebook
├── results/                # Saved models, plots, and outputs
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Usage

### Running the Notebook

1. Open the main notebook:
   ```bash
   jupyter notebook notebooks/pneumonia_detection.ipynb
   ```

2. Run all cells sequentially. The notebook includes:
   - Dataset loading and visualization
   - Model initialization
   - Training with advanced augmentation
   - Model evaluation
   - Grad-CAM visualization
   - Performance metrics and visualizations

### Key Configuration Options

In the notebook, you can configure:

- **Advanced Augmentation**: Enable/disable MixUp or CutMix
  ```python
  USE_ADVANCED_AUG = True
  AUG_STRATEGY = 'mixup'  # or 'cutmix'
  ```

- **Class Balancing**: Choose loss function for handling imbalance
  ```python
  USE_WEIGHTED_LOSS = True  # Weighted Cross Entropy
  USE_FOCAL_LOSS = False    # Focal Loss
  ```

- **Training Hyperparameters**:
  ```python
  NUM_EPOCHS = 15
  LEARNING_RATE = 1e-4
  BATCH_SIZE = 32
  ```

## Features

### Baseline Implementation
- ResNet18 architecture with transfer learning
- Image preprocessing and augmentation
- Training with validation monitoring
- Comprehensive evaluation metrics

### Creative Feature 1: Grad-CAM Visualization
- Visualizes which regions of X-ray images the model focuses on
- Generates attention heatmaps for model interpretability
- Helps validate that the model is looking at medically relevant areas
- Implementation in `utils/gradcam.py`

### Creative Feature 2: Advanced Augmentation & Class Balancing
- **MixUp/CutMix**: Advanced data augmentation techniques for regularization
- **Weighted Loss**: Handles class imbalance using inverse frequency weighting
- **Focal Loss**: Alternative loss function for imbalanced datasets
- Implementation in `utils/advanced_augmentation.py`

## Results

After training, the following outputs are saved to `results/`:
- `best_model.pth`: Best model checkpoint
- `training_curves.png`: Training and validation curves
- `confusion_matrix.png`: Confusion matrix heatmap
- `roc_curve.png`: ROC curve
- `pr_curve.png`: Precision-Recall curve
- `sample_predictions.png`: Sample predictions with labels
- `gradcam_visualization.png`: Grad-CAM attention heatmaps
- `class_distribution.png`: Class distribution charts

## Evaluation Metrics

The model is evaluated using:
- Accuracy
- Precision, Recall, F1-Score (overall and per-class)
- ROC-AUC
- Average Precision
- Confusion Matrix

## Technical Details

### Model Architecture
- **Base**: ResNet18 (pretrained on ImageNet)
- **Modification**: Final FC layer replaced for binary classification
- **Transfer Learning**: Fine-tuning all layers

### Data Augmentation
- **Training**: Random horizontal flip, rotation, color jitter, affine transforms
- **Advanced**: MixUp or CutMix (optional)
- **Validation/Test**: Only normalization and resize

### Training Strategy
- Optimizer: Adam with weight decay
- Learning Rate: 1e-4 with ReduceLROnPlateau scheduler
- Early Stopping: Based on validation accuracy
- Batch Size: 32

## Requirements

See `requirements.txt` for full list. Key dependencies:
- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- scikit-learn >= 1.0.0
- matplotlib, seaborn for visualization
- opencv-python for image processing

## Notes

- GPU is highly recommended for training (training on CPU will be very slow)
- The dataset may have class imbalance; the code includes options to handle this
- Training time: ~30-60 minutes on a modern GPU (NVIDIA RTX 3060 or better)
- Model checkpoints are automatically saved during training

## Future Improvements

- Experiment with other architectures (ResNet50, EfficientNet)
- Implement ensemble methods
- Add more sophisticated augmentation techniques
- Explore attention mechanisms
- Implement model compression techniques

## License

This project is for educational purposes as part of COMP3057 Intro to AI and ML course.

## References

- Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- ResNet Paper: [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- Grad-CAM Paper: [Grad-CAM: Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02391)
- MixUp Paper: [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412)
- CutMix Paper: [CutMix: Regularization Strategy to Train Strong Classifiers](https://arxiv.org/abs/1905.04899)
- Focal Loss Paper: [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002)

