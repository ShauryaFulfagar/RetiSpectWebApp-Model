"""
Improved Model Training Script with Advanced Accuracy Optimization Techniques
This script implements multiple strategies to improve model accuracy:
1. Proper VGG16 preprocessing
2. Enhanced architecture with Batch Normalization
3. Fine-tuning of top VGG16 layers
4. Advanced callbacks (ReduceLROnPlateau, EarlyStopping)
5. Stratified split and class weights
6. Improved data augmentation

Note: This script uses keras imported from TensorFlow (via 'import keras').
For TensorFlow 2.x, keras is integrated and importing it directly works seamlessly.
If you encounter issues, you can use 'from tensorflow import keras' instead.
"""

import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.utils import shuffle, class_weight
from keras.preprocessing.image import ImageDataGenerator
from keras.applications.vgg16 import VGG16, preprocess_input
from keras.models import Sequential, Model
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from keras.optimizers import Adam
from keras.utils import to_categorical
from keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from keras.regularizers import l2
import matplotlib.pyplot as plt

# Configuration
PATH = "./dataset"
img_rows, img_cols = 224, 224
num_channel = 3
num_epoch = 100
batch_size = 32
initial_lr = 0.0001

# Load and preprocess data
data_dir_list = os.listdir(PATH)
img_data_list = []
classes_names_list = []
target_column = []

print("Loading dataset...")
for dataset in data_dir_list:
    classes_names_list.append(dataset)
    img_list = os.listdir(PATH + "/" + dataset)
    print(f"Loading {len(img_list)} images from {dataset}")
    for img in img_list:
        input_img = cv2.imread(PATH + "/" + dataset + "/" + img)
        if input_img is not None:
            # Resize image
            input_img_resize = cv2.resize(input_img, (img_rows, img_cols))
            img_data_list.append(input_img_resize)
            target_column.append(dataset)

img_data = np.array(img_data_list, dtype='float32')
target_column = np.array(target_column)

print(f"Total images loaded: {len(img_data)}")
print(f"Classes: {classes_names_list}")

# Encode labels
label_encoder = LabelEncoder()
target_column_encoded = label_encoder.fit_transform(target_column)
target_column_onehot = to_categorical(target_column_encoded)

# Shuffle data
img_data, target_column_onehot, target_column_encoded = shuffle(
    img_data, target_column_onehot, target_column_encoded, random_state=42
)

# Stratified train-test split
X_train, X_test, y_train, y_test, y_train_encoded, y_test_encoded = train_test_split(
    img_data, target_column_onehot, target_column_encoded, 
    test_size=0.2, random_state=42, stratify=target_column_encoded
)

# Further split training data for validation
# Get the encoded labels for current training set
y_train_classes = np.argmax(y_train, axis=1)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train_classes
)

print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Test samples: {len(X_test)}")

# Apply VGG16 preprocessing
X_train = preprocess_input(X_train)
X_val = preprocess_input(X_val)
X_test = preprocess_input(X_test)

# Calculate class weights for imbalanced datasets
y_train_classes = np.argmax(y_train, axis=1)
class_weights = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y_train_classes),
    y=y_train_classes
)
class_weight_dict = dict(enumerate(class_weights))
print(f"Class weights: {class_weight_dict}")

# Build improved model
print("Building improved model...")
base_model = VGG16(weights='imagenet', include_top=False, 
                   input_shape=(img_rows, img_cols, num_channel))

# Create enhanced top model
top_model = Sequential([
    GlobalAveragePooling2D(input_shape=base_model.output_shape[1:]),
    Dense(512, activation='relu', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.5),
    Dense(256, activation='relu', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.4),
    Dense(len(classes_names_list), activation='softmax')
])

model = Model(inputs=base_model.input, outputs=top_model(base_model.output))

# Initially freeze base model layers
for layer in base_model.layers:
    layer.trainable = False

# Compile model
model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=initial_lr),
    metrics=['accuracy']
)

print(model.summary())

# Enhanced data augmentation
datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=False,  # Not suitable for retinal images
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

# Setup callbacks
checkpoint = ModelCheckpoint(
    'best_model_improved.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-7,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

# Phase 1: Train with frozen base
print("\n=== Phase 1: Training with frozen VGG16 layers ===")
history_phase1 = model.fit(
    datagen.flow(X_train, y_train, batch_size=batch_size),
    steps_per_epoch=len(X_train) // batch_size,
    epochs=30,
    validation_data=(X_val, y_val),
    callbacks=[checkpoint, reduce_lr],
    class_weight=class_weight_dict,
    verbose=1
)

# Phase 2: Fine-tune top VGG16 layers
print("\n=== Phase 2: Fine-tuning top VGG16 layers ===")
# Unfreeze the top layers of VGG16
for layer in base_model.layers[-4:]:
    layer.trainable = True

# Recompile with lower learning rate for fine-tuning
model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=initial_lr / 10),
    metrics=['accuracy']
)

checkpoint_finetune = ModelCheckpoint(
    'best_model_improved_finetuned.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

history_phase2 = model.fit(
    datagen.flow(X_train, y_train, batch_size=batch_size),
    steps_per_epoch=len(X_train) // batch_size,
    epochs=50,
    validation_data=(X_val, y_val),
    callbacks=[checkpoint_finetune, reduce_lr, early_stop],
    class_weight=class_weight_dict,
    verbose=1
)

# Load best weights
model.load_weights('best_model_improved_finetuned.h5')

# Evaluate on test set
print("\n=== Final Evaluation ===")
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Combine histories
history_combined = {
    'accuracy': history_phase1.history['accuracy'] + history_phase2.history['accuracy'],
    'val_accuracy': history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy'],
    'loss': history_phase1.history['loss'] + history_phase2.history['loss'],
    'val_loss': history_phase1.history['val_loss'] + history_phase2.history['val_loss']
}

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history_combined['accuracy'], label='Train Accuracy', color='#44cc29')
plt.plot(history_combined['val_accuracy'], label='Val Accuracy', color='#25a2cf')
plt.axvline(x=30, color='red', linestyle='--', label='Fine-tuning starts')
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(loc='lower right')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history_combined['loss'], label='Train Loss', color='#ffcc00')
plt.plot(history_combined['val_loss'], label='Val Loss', color='#ff0037')
plt.axvline(x=30, color='red', linestyle='--', label='Fine-tuning starts')
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(loc='upper right')
plt.grid(True)

plt.tight_layout()
plt.savefig('improved_model_training_history.png', dpi=300)
print("\nTraining history saved to 'improved_model_training_history.png'")
