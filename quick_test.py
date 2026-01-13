"""
Quick Test Script - Test improvements with minimal dataset
This script allows quick validation of model improvements with a small subset of data
Useful for rapid prototyping and debugging before full training
"""

import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from keras.preprocessing.image import ImageDataGenerator
from keras.applications.vgg16 import VGG16, preprocess_input
from keras.models import Model
from keras.layers import Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from keras.optimizers import Adam
from keras.utils import to_categorical
from keras.callbacks import ModelCheckpoint, EarlyStopping
from keras.regularizers import l2
import matplotlib.pyplot as plt

# Configuration - Quick test settings
PATH = "./dataset"
img_rows, img_cols = 224, 224
num_channel = 3
num_epoch = 10  # Reduced for quick testing
batch_size = 16  # Smaller batch for quick testing
initial_lr = 0.001  # Higher LR for faster convergence in test
MAX_IMAGES_PER_CLASS = 50  # Limit images per class for quick testing

print("="*60)
print("QUICK TEST MODE - Using limited dataset")
print("="*60)

# Load limited dataset
data_dir_list = os.listdir(PATH)
img_data_list = []
classes_names_list = []
target_column = []

print("\nLoading limited dataset...")
for dataset in data_dir_list:
    classes_names_list.append(dataset)
    img_list = os.listdir(PATH + "/" + dataset)[:MAX_IMAGES_PER_CLASS]
    print(f"Loading {len(img_list)} images from {dataset} (max {MAX_IMAGES_PER_CLASS})")
    for img in img_list:
        input_img = cv2.imread(PATH + "/" + dataset + "/" + img)
        if input_img is not None:
            input_img_resize = cv2.resize(input_img, (img_rows, img_cols))
            img_data_list.append(input_img_resize)
            target_column.append(dataset)

img_data = np.array(img_data_list, dtype='float32')
target_column = np.array(target_column)

print(f"\nTotal images loaded: {len(img_data)}")
print(f"Classes: {classes_names_list}")

if len(img_data) < 20:
    print("\n⚠️  WARNING: Very small dataset. Results may not be meaningful.")
    print("Consider using more images for reliable testing.")

# Encode labels
label_encoder = LabelEncoder()
target_column_encoded = label_encoder.fit_transform(target_column)
target_column_onehot = to_categorical(target_column_encoded)

# Shuffle
img_data, target_column_onehot = shuffle(img_data, target_column_onehot, random_state=42)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    img_data, target_column_onehot, test_size=0.2, random_state=42, stratify=target_column
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=np.argmax(y_train, axis=1)
)

print(f"\nData split:")
print(f"  Training: {len(X_train)} samples")
print(f"  Validation: {len(X_val)} samples")
print(f"  Test: {len(X_test)} samples")

# Preprocess
X_train = preprocess_input(X_train)
X_val = preprocess_input(X_val)
X_test = preprocess_input(X_test)

print("\n" + "="*60)
print("BASELINE MODEL (Simple transfer learning)")
print("="*60)

# Baseline model - Simple transfer learning
base_model_simple = VGG16(weights='imagenet', include_top=False,
                         input_shape=(img_rows, img_cols, num_channel))

x = base_model_simple.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(len(classes_names_list), activation='softmax')(x)

model_baseline = Model(inputs=base_model_simple.input, outputs=predictions)

for layer in base_model_simple.layers:
    layer.trainable = False

model_baseline.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=initial_lr),
    metrics=['accuracy']
)

print(f"\nBaseline model parameters: {model_baseline.count_params():,}")
print("Training baseline model...")

history_baseline = model_baseline.fit(
    X_train, y_train,
    batch_size=batch_size,
    epochs=num_epoch,
    validation_data=(X_val, y_val),
    verbose=1
)

loss_baseline, acc_baseline = model_baseline.evaluate(X_test, y_test, verbose=0)
print(f"\nBaseline Test Accuracy: {acc_baseline * 100:.2f}%")
print(f"Baseline Test Loss: {loss_baseline:.4f}")

print("\n" + "="*60)
print("IMPROVED MODEL (With enhancements)")
print("="*60)

# Improved model - With all enhancements
base_model_improved = VGG16(weights='imagenet', include_top=False,
                           input_shape=(img_rows, img_cols, num_channel))

x = base_model_improved.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
predictions = Dense(len(classes_names_list), activation='softmax')(x)

model_improved = Model(inputs=base_model_improved.input, outputs=predictions)

for layer in base_model_improved.layers:
    layer.trainable = False

model_improved.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=initial_lr),
    metrics=['accuracy']
)

print(f"\nImproved model parameters: {model_improved.count_params():,}")
print("Training improved model...")

# Add data augmentation for improved model
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    zoom_range=0.15,
    fill_mode='nearest'
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True,
    verbose=1
)

history_improved = model_improved.fit(
    datagen.flow(X_train, y_train, batch_size=batch_size),
    steps_per_epoch=len(X_train) // batch_size,
    epochs=num_epoch,
    validation_data=(X_val, y_val),
    callbacks=[early_stop],
    verbose=1
)

loss_improved, acc_improved = model_improved.evaluate(X_test, y_test, verbose=0)
print(f"\nImproved Test Accuracy: {acc_improved * 100:.2f}%")
print(f"Improved Test Loss: {loss_improved:.4f}")

# Compare results
print("\n" + "="*60)
print("COMPARISON RESULTS")
print("="*60)

improvement = (acc_improved - acc_baseline) * 100
improvement_pct = (improvement / (acc_baseline * 100)) * 100 if acc_baseline > 0 else 0

print(f"\nBaseline Model:")
print(f"  Test Accuracy: {acc_baseline * 100:.2f}%")
print(f"  Test Loss: {loss_baseline:.4f}")

print(f"\nImproved Model:")
print(f"  Test Accuracy: {acc_improved * 100:.2f}%")
print(f"  Test Loss: {loss_improved:.4f}")

print(f"\nImprovement:")
print(f"  Absolute: {improvement:+.2f} percentage points")
print(f"  Relative: {improvement_pct:+.2f}%")

if improvement > 0:
    print(f"\n✓ Improved model is BETTER by {improvement:.2f} percentage points!")
elif improvement < 0:
    print(f"\n⚠️  Baseline model performed better by {-improvement:.2f} percentage points")
    print("   This can happen with small datasets. Try with more data.")
else:
    print(f"\n→ Both models performed equally")

# Plot comparison
plt.figure(figsize=(15, 5))

# Accuracy comparison
plt.subplot(1, 3, 1)
plt.plot(history_baseline.history['accuracy'], label='Baseline Train', color='#3498db', linestyle='--')
plt.plot(history_baseline.history['val_accuracy'], label='Baseline Val', color='#3498db')
plt.plot(history_improved.history['accuracy'], label='Improved Train', color='#e74c3c', linestyle='--')
plt.plot(history_improved.history['val_accuracy'], label='Improved Val', color='#e74c3c')
plt.title('Training Accuracy Comparison', fontweight='bold')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True, alpha=0.3)

# Loss comparison
plt.subplot(1, 3, 2)
plt.plot(history_baseline.history['loss'], label='Baseline Train', color='#3498db', linestyle='--')
plt.plot(history_baseline.history['val_loss'], label='Baseline Val', color='#3498db')
plt.plot(history_improved.history['loss'], label='Improved Train', color='#e74c3c', linestyle='--')
plt.plot(history_improved.history['val_loss'], label='Improved Val', color='#e74c3c')
plt.title('Training Loss Comparison', fontweight='bold')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True, alpha=0.3)

# Final test accuracy bar chart
plt.subplot(1, 3, 3)
models = ['Baseline', 'Improved']
accuracies = [acc_baseline * 100, acc_improved * 100]
colors = ['#3498db', '#e74c3c']
bars = plt.bar(models, accuracies, color=colors)
plt.title('Test Accuracy Comparison', fontweight='bold')
plt.ylabel('Accuracy (%)')
plt.ylim([0, 100])
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
plt.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('quick_test_comparison.png', dpi=300)
print("\n✓ Comparison plot saved: quick_test_comparison.png")

print("\n" + "="*60)
print("Quick test completed!")
print("="*60)
print("\n📝 Note: This is a quick test with limited data and epochs.")
print("   For accurate results, run the full training scripts:")
print("   - app_model_improved.py")
print("   - app_model_resnet.py")
print("   - app_model_ensemble.py")
