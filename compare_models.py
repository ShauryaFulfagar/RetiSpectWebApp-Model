"""
Model Comparison and Evaluation Script
This script loads trained models and compares their performance.
"""

import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import classification_report, confusion_matrix
from keras.models import load_model
from keras.applications.vgg16 import preprocess_input as vgg_preprocess
from keras.applications.resnet50 import preprocess_input as resnet_preprocess
from keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
PATH = "./dataset"
img_rows, img_cols = 224, 224

# Model files to compare
MODELS = {
    'Original VGG16': 'best_model.h5',
    'Improved VGG16': 'best_model_improved_finetuned.h5',
    'ResNet50': 'best_model_resnet50_finetuned.h5',
}

print("Loading dataset...")
data_dir_list = os.listdir(PATH)
img_data_list = []
target_column = []

for dataset in data_dir_list:
    img_list = os.listdir(PATH + "/" + dataset)
    for img in img_list:
        input_img = cv2.imread(PATH + "/" + dataset + "/" + img)
        if input_img is not None:
            input_img_resize = cv2.resize(input_img, (img_rows, img_cols))
            img_data_list.append(input_img_resize)
            target_column.append(dataset)

img_data = np.array(img_data_list, dtype='float32')
target_column = np.array(target_column)
classes_names = sorted(list(set(target_column)))

print(f"Total images: {len(img_data)}")
print(f"Classes: {classes_names}")

# Encode labels
label_encoder = LabelEncoder()
target_column_encoded = label_encoder.fit_transform(target_column)
target_column_onehot = to_categorical(target_column_encoded)

# Split (same seed as training)
img_data, target_column_onehot, target_column_encoded = shuffle(
    img_data, target_column_onehot, target_column_encoded, random_state=42
)

X_train, X_test, y_train, y_test, _, y_test_encoded = train_test_split(
    img_data, target_column_onehot, target_column_encoded,
    test_size=0.2, random_state=42, stratify=target_column_encoded
)

print(f"Test samples: {len(X_test)}")

# Evaluate models
results = {}
predictions = {}

for model_name, model_file in MODELS.items():
    if not os.path.exists(model_file):
        print(f"\n⚠️  {model_name} model file not found: {model_file}")
        continue
    
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print('='*60)
    
    try:
        # Load model
        model = load_model(model_file)
        
        # Preprocess based on model type
        if 'resnet' in model_name.lower():
            X_test_prep = resnet_preprocess(X_test.copy())
        else:
            X_test_prep = vgg_preprocess(X_test.copy())
        
        # Evaluate
        test_loss, test_accuracy = model.evaluate(X_test_prep, y_test, verbose=0)
        
        # Get predictions
        y_pred = model.predict(X_test_prep, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Store results
        results[model_name] = {
            'loss': test_loss,
            'accuracy': test_accuracy,
            'predictions': y_pred_classes
        }
        
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test_encoded, y_pred_classes, 
                                   target_names=classes_names, digits=3))
        
        # Confusion matrix
        cm = confusion_matrix(y_test_encoded, y_pred_classes)
        predictions[model_name] = {
            'y_pred': y_pred_classes,
            'confusion_matrix': cm
        }
        
    except Exception as e:
        print(f"Error evaluating {model_name}: {e}")

if not results:
    print("\n⚠️  No models were successfully evaluated.")
    print("Please train the models first using the training scripts.")
    exit(1)

# Plot comparison
print("\n" + "="*60)
print("Generating comparison plots...")
print("="*60)

# Accuracy comparison bar plot
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
model_names = list(results.keys())
accuracies = [results[m]['accuracy'] * 100 for m in model_names]
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6'][:len(model_names)]
bars = plt.bar(model_names, accuracies, color=colors)
plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy (%)', fontsize=12)
plt.ylim([0, 100])
plt.xticks(rotation=15, ha='right')
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')
plt.grid(True, axis='y', alpha=0.3)

plt.subplot(1, 2, 2)
losses = [results[m]['loss'] for m in model_names]
bars = plt.bar(model_names, losses, color=colors)
plt.title('Model Loss Comparison', fontsize=14, fontweight='bold')
plt.ylabel('Loss', fontsize=12)
plt.xticks(rotation=15, ha='right')
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
plt.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: model_comparison.png")

# Plot confusion matrices
n_models = len(predictions)
fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
if n_models == 1:
    axes = [axes]

for idx, (model_name, pred_data) in enumerate(predictions.items()):
    cm = pred_data['confusion_matrix']
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=classes_names, yticklabels=classes_names,
                ax=axes[idx], cbar_kws={'label': 'Proportion'})
    axes[idx].set_title(f'{model_name}\nConfusion Matrix', fontweight='bold')
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xlabel('Predicted Label')
    axes[idx].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
print("✓ Saved: confusion_matrices.png")

# Save summary to file
with open('model_comparison_results.txt', 'w') as f:
    f.write("="*60 + "\n")
    f.write("MODEL COMPARISON RESULTS\n")
    f.write("="*60 + "\n\n")
    
    # Sort by accuracy
    sorted_models = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    f.write("Models ranked by accuracy:\n")
    f.write("-"*60 + "\n")
    for rank, (model_name, metrics) in enumerate(sorted_models, 1):
        f.write(f"{rank}. {model_name}\n")
        f.write(f"   Accuracy: {metrics['accuracy']*100:.2f}%\n")
        f.write(f"   Loss: {metrics['loss']:.4f}\n\n")
    
    f.write("\n" + "="*60 + "\n")
    f.write("DETAILED METRICS\n")
    f.write("="*60 + "\n\n")
    
    for model_name in results.keys():
        f.write(f"\n{model_name}:\n")
        f.write("-"*60 + "\n")
        y_pred_classes = predictions[model_name]['y_pred']
        report = classification_report(y_test_encoded, y_pred_classes,
                                      target_names=classes_names, digits=3)
        f.write(report)
        f.write("\n")

print("✓ Saved: model_comparison_results.txt")

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
print(f"🏆 Best Model: {best_model[0]}")
print(f"   Accuracy: {best_model[1]['accuracy']*100:.2f}%")
print(f"   Loss: {best_model[1]['loss']:.4f}")

if len(results) > 1:
    worst_model = min(results.items(), key=lambda x: x[1]['accuracy'])
    improvement = (best_model[1]['accuracy'] - worst_model[1]['accuracy']) * 100
    print(f"\n📈 Improvement over baseline: {improvement:.2f} percentage points")

print("\n✓ Comparison complete!")
