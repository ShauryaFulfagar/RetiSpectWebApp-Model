# Model Accuracy Improvement Experiments

This document outlines various strategies implemented to improve the accuracy of the RetiSpect retinal disease classification model.

## Overview

The original models (`app-model.py` and `appOptimiser.py`) use VGG16 transfer learning with frozen base layers. This experiment branch explores multiple approaches to increase model accuracy.

## Experimental Models

### 1. Improved VGG16 Model (`app_model_improved.py`)

**Key Improvements:**
- ✅ Proper VGG16 preprocessing using `preprocess_input`
- ✅ Enhanced architecture with BatchNormalization layers
- ✅ GlobalAveragePooling2D instead of Flatten (reduces parameters)
- ✅ Deeper dense layers (512 → 256 units) with L2 regularization
- ✅ Two-phase training: frozen base → fine-tuned top layers
- ✅ Stratified train-validation-test split (68%-12%-20%)
- ✅ Class weights to handle imbalanced datasets
- ✅ ReduceLROnPlateau callback for adaptive learning rate
- ✅ EarlyStopping to prevent overfitting
- ✅ Enhanced data augmentation with brightness adjustment

**Architecture:**
```
VGG16 Base (frozen initially)
  ↓
GlobalAveragePooling2D
  ↓
Dense(512) + BatchNorm + Dropout(0.5) + L2
  ↓
Dense(256) + BatchNorm + Dropout(0.4) + L2
  ↓
Dense(num_classes, softmax)
```

**Training Strategy:**
- Phase 1: 30 epochs with frozen VGG16 (lr=0.0001)
- Phase 2: 50 epochs with top 4 VGG16 layers unfrozen (lr=0.00001)

### 2. ResNet50 Model (`app_model_resnet.py`)

**Why ResNet50?**
- Residual connections enable better gradient flow
- Deeper architecture (50 layers vs VGG16's 16)
- Better feature extraction for complex patterns
- Often superior for medical imaging tasks

**Key Features:**
- Same preprocessing and training pipeline as improved VGG16
- ResNet50-specific preprocessing
- Fine-tuning of last 20 layers in phase 2
- Identical callbacks and augmentation strategy

**Architecture:**
```
ResNet50 Base (frozen initially)
  ↓
GlobalAveragePooling2D
  ↓
Dense(512) + BatchNorm + Dropout(0.5) + L2
  ↓
Dense(256) + BatchNorm + Dropout(0.4) + L2
  ↓
Dense(num_classes, softmax)
```

### 3. Ensemble Model (`app_model_ensemble.py`)

**Ensemble Strategy:**
Combines predictions from multiple architectures to achieve higher accuracy than individual models.

**Models Combined:**
1. VGG16
2. ResNet50

**Ensemble Methods:**
1. **Average Ensemble**: Average the prediction probabilities
2. **Voting Ensemble**: Majority vote with confidence-based tie-breaking

**Expected Benefits:**
- Reduced variance
- Better generalization
- Robustness to individual model weaknesses

## Comparison of Approaches

| Feature | Original | Improved VGG16 | ResNet50 | Ensemble |
|---------|----------|----------------|----------|----------|
| Architecture | VGG16 | VGG16 | ResNet50 | VGG16 + ResNet50 |
| Preprocessing | Basic normalization | VGG16 preprocess | ResNet50 preprocess | Model-specific |
| Fine-tuning | ❌ | ✅ (top 4 layers) | ✅ (top 20 layers) | ✅ |
| Validation Set | ❌ | ✅ | ✅ | ✅ |
| Class Weights | ❌ | ✅ | ✅ | ✅ |
| Batch Normalization | ❌ | ✅ | ✅ | ✅ |
| L2 Regularization | ❌ | ✅ | ✅ | ✅ |
| Learning Rate Reduction | Manual | ReduceLROnPlateau | ReduceLROnPlateau | ReduceLROnPlateau |
| Early Stopping | ❌ | ✅ | ✅ | ✅ |
| Training Phases | 1 | 2 | 2 | 1 per model |

## How to Use

### Prerequisites
```bash
pip install tensorflow keras opencv-python scikit-learn matplotlib numpy
```

### Dataset Structure
Ensure your dataset is organized as:
```
dataset/
  ├── Cataract/
  ├── Diabetic Retinopathy/
  ├── Glaucoma/
  └── Normal/
```

### Running Experiments

**1. Improved VGG16:**
```bash
python app_model_improved.py
```
Output: `best_model_improved_finetuned.h5`, `improved_model_training_history.png`

**2. ResNet50:**
```bash
python app_model_resnet.py
```
Output: `best_model_resnet50_finetuned.h5`, `resnet50_model_training_history.png`

**3. Ensemble:**
```bash
python app_model_ensemble.py
```
Output: `best_model_ensemble_vgg16.h5`, `best_model_ensemble_resnet50.h5`, `ensemble_model_comparison.png`, `ensemble_results.txt`

## Key Improvements Explained

### 1. Proper Preprocessing
Each pre-trained model expects specific input normalization:
- VGG16: Subtracts ImageNet mean (BGR)
- ResNet50: Zero-centers and scales
Using correct preprocessing ensures optimal transfer learning.

### 2. Fine-tuning Strategy
- **Phase 1**: Train only top layers with frozen base (learn task-specific features)
- **Phase 2**: Unfreeze top base layers and fine-tune with lower learning rate (adapt features)

### 3. Regularization Techniques
- **Dropout**: Randomly drop neurons during training (prevents co-adaptation)
- **Batch Normalization**: Normalizes layer inputs (stabilizes training)
- **L2 Regularization**: Penalizes large weights (prevents overfitting)
- **Class Weights**: Gives more importance to underrepresented classes

### 4. Adaptive Learning Rate
- **ReduceLROnPlateau**: Reduces learning rate when validation loss plateaus
- Helps escape local minima and fine-tune convergence

### 5. Early Stopping
- Monitors validation loss
- Restores best weights when training stops improving
- Prevents overfitting on training data

### 6. Data Augmentation Enhancements
- Brightness range: Simulates different lighting conditions
- Multiple geometric transforms: Increases data diversity
- No vertical flips: Maintains retinal image orientation

## Expected Accuracy Improvements

Based on typical improvements from these techniques:

1. **Proper preprocessing**: +2-5% accuracy
2. **Fine-tuning**: +3-7% accuracy
3. **Regularization (BatchNorm + Dropout + L2)**: +2-4% accuracy
4. **Adaptive callbacks**: +1-3% accuracy
5. **Class weights (if imbalanced)**: +2-5% accuracy
6. **Better architecture (ResNet50)**: +3-8% accuracy
7. **Ensemble methods**: +1-4% accuracy over best individual

**Cumulative potential improvement: 10-25% over baseline**

## Monitoring Training

All scripts generate training history plots showing:
- Training vs Validation Accuracy
- Training vs Validation Loss
- Fine-tuning transition point (red line)

Look for:
- ✅ Increasing validation accuracy
- ✅ Decreasing validation loss
- ✅ Small gap between train and validation metrics
- ❌ Large gap = overfitting (increase regularization)
- ❌ Both metrics poor = underfitting (decrease regularization, increase capacity)

## Model Selection

After running experiments:

1. Compare test accuracies from all models
2. Check validation curves for overfitting
3. Consider inference speed requirements:
   - VGG16: Slower but proven
   - ResNet50: Faster inference, better accuracy
   - Ensemble: Best accuracy, slowest inference
4. Select best model based on accuracy-speed tradeoff

## Next Steps

If further improvement is needed:

1. **Data Quality**: Review and augment dataset
2. **Hyperparameter Tuning**: Grid search on learning rates, dropout rates, layer sizes
3. **More Architectures**: Try EfficientNet, DenseNet, InceptionV3
4. **Advanced Augmentation**: Mixup, CutMix, AutoAugment
5. **Post-processing**: Calibrate probabilities, adjust decision thresholds
6. **Focal Loss**: For highly imbalanced classes
7. **Attention Mechanisms**: Add attention layers to focus on relevant regions

## Notes

- All models use the same random seeds (42) for reproducibility
- GPU is recommended for training (especially for ensemble)
- Training time varies: VGG16 (~2-4 hrs), ResNet50 (~3-5 hrs), Ensemble (~5-8 hrs)
- Models automatically save best weights based on validation accuracy
