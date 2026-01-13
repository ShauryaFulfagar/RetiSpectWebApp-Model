# Quick Start Guide - Accuracy Improvement Experiments

This guide will help you quickly get started with running accuracy improvement experiments.

## Prerequisites

1. **Python Environment**: Python 3.7 or higher
2. **GPU**: Recommended for faster training (CUDA-compatible GPU)
3. **Dataset**: Retinal images organized in class folders

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install tensorflow keras opencv-python scikit-learn matplotlib seaborn numpy pandas
```

### 2. Prepare Dataset

Organize your dataset in the following structure:
```
dataset/
  ├── Cataract/
  │   ├── image1.jpg
  │   ├── image2.jpg
  │   └── ...
  ├── Diabetic Retinopathy/
  │   └── ...
  ├── Glaucoma/
  │   └── ...
  └── Normal/
      └── ...
```

## Running Experiments

### Option 1: Improved VGG16 (Recommended for first try)

Best balance of performance and training time.

```bash
python app_model_improved.py
```

**Expected time**: 2-4 hours on GPU, 8-12 hours on CPU
**Output**: 
- `best_model_improved_finetuned.h5` - Best model weights
- `improved_model_training_history.png` - Training curves

### Option 2: ResNet50

Often achieves higher accuracy than VGG16.

```bash
python app_model_resnet.py
```

**Expected time**: 3-5 hours on GPU, 10-15 hours on CPU
**Output**:
- `best_model_resnet50_finetuned.h5` - Best model weights
- `resnet50_model_training_history.png` - Training curves

### Option 3: Ensemble (Best Accuracy)

Combines multiple models for highest accuracy.

```bash
python app_model_ensemble.py
```

**Expected time**: 5-8 hours on GPU, 15-20 hours on CPU
**Output**:
- `best_model_ensemble_vgg16.h5` - VGG16 model
- `best_model_ensemble_resnet50.h5` - ResNet50 model
- `ensemble_model_comparison.png` - Comparison plot
- `ensemble_results.txt` - Detailed results

## Comparing Results

After training one or more models, compare their performance:

```bash
python compare_models.py
```

**Output**:
- `model_comparison.png` - Accuracy and loss comparison
- `confusion_matrices.png` - Confusion matrices for each model
- `model_comparison_results.txt` - Detailed metrics

## Understanding the Output

### Training History Plots

- **Accuracy Plot**: Shows training and validation accuracy over epochs
  - ✅ Good: Validation accuracy increases and stabilizes
  - ❌ Bad: Large gap between train and validation (overfitting)

- **Loss Plot**: Shows training and validation loss over epochs
  - ✅ Good: Both decrease and converge
  - ❌ Bad: Validation loss increases (overfitting)

### Model Comparison

The comparison script shows:
1. **Accuracy Bar Chart**: Which model performs best
2. **Loss Bar Chart**: Which model has lowest loss
3. **Confusion Matrices**: Per-class performance
4. **Classification Reports**: Precision, recall, F1-score per class

## Troubleshooting

### Out of Memory Error

**Problem**: GPU runs out of memory during training

**Solutions**:
1. Reduce batch size in the script (e.g., change `batch_size = 32` to `batch_size = 16`)
2. Use CPU instead (slower but uses system RAM):
   ```bash
   CUDA_VISIBLE_DEVICES="" python app_model_improved.py
   ```

### Dataset Not Found

**Problem**: `FileNotFoundError: [Errno 2] No such file or directory: './dataset'`

**Solution**: Create the `dataset` folder and organize images as shown above

### Model File Not Found (during comparison)

**Problem**: `model file not found` when running `compare_models.py`

**Solution**: Train the models first using the training scripts

### Slow Training

**Problem**: Training takes very long

**Solutions**:
1. Use GPU if available
2. Reduce number of epochs (e.g., change `num_epoch = 100` to `num_epoch = 50`)
3. Reduce dataset size for quick testing
4. Use the ensemble script with fewer models

## Customization

### Adjusting Hyperparameters

Edit the configuration section at the top of each script:

```python
# Configuration
PATH = "./dataset"           # Dataset path
img_rows, img_cols = 224, 224  # Image dimensions
num_epoch = 100              # Number of training epochs
batch_size = 32              # Batch size
initial_lr = 0.0001          # Initial learning rate
```

### Changing Image Size

If your images are different sizes, adjust `img_rows` and `img_cols`:
- Smaller (e.g., 128x128): Faster training, potentially lower accuracy
- Larger (e.g., 299x299): Better for InceptionV3, slower training

### Modifying Architecture

To experiment with different layer sizes, edit the model building section:

```python
Dense(512, activation='relu')  # Change 512 to experiment
Dense(256, activation='relu')  # Change 256 to experiment
```

## Tips for Best Results

1. **Start Small**: Test with improved VGG16 first
2. **Monitor Training**: Watch the accuracy/loss plots
3. **Use Class Weights**: Already implemented for imbalanced datasets
4. **Try Different Models**: ResNet50 often outperforms VGG16
5. **Ensemble Last**: Use ensemble if single models aren't sufficient
6. **Validate Properly**: Scripts include validation sets to prevent overfitting

## Next Steps After Training

1. **Evaluate**: Run `compare_models.py` to see results
2. **Select Best Model**: Choose based on test accuracy and inference speed
3. **Deploy**: Use the best `.h5` file in your application
4. **Update app.py**: Point `model = load_model('path')` to your best model

## Getting Help

If you encounter issues:
1. Check the error message carefully
2. Verify dataset structure matches expected format
3. Ensure all dependencies are installed
4. Check GPU memory if using GPU
5. Review the documentation in `ACCURACY_IMPROVEMENTS.md`

## Performance Expectations

Based on typical medical imaging datasets:

- **Baseline (original)**: 70-85% accuracy
- **Improved VGG16**: 75-90% accuracy (+5-10%)
- **ResNet50**: 78-92% accuracy (+8-12%)
- **Ensemble**: 80-94% accuracy (+10-15%)

Actual results depend on:
- Dataset quality and size
- Class balance
- Image quality
- Domain complexity

Good luck with your experiments! 🚀
