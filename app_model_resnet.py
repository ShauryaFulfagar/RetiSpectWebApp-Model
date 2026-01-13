"""
Alternative Model using ResNet50 Architecture
This script uses ResNet50 instead of VGG16 for comparison.
ResNet50 often performs better on medical imaging tasks due to:
1. Residual connections that help with gradient flow
2. Deeper architecture (50 layers vs VGG16's 16)
3. Better feature extraction capabilities
"""

import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle, class_weight
from keras.preprocessing.image import ImageDataGenerator
from keras.applications.resnet50 import ResNet50, preprocess_input
from keras.models import Model
from keras.layers import Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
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

# Create validation set
# Get the encoded labels for current training set
y_train_classes = np.argmax(y_train, axis=1)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train_classes
)

print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Test samples: {len(X_test)}")

# Apply ResNet50 preprocessing
X_train = preprocess_input(X_train)
X_val = preprocess_input(X_val)
X_test = preprocess_input(X_test)

# Calculate class weights
y_train_classes = np.argmax(y_train, axis=1)
class_weights = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y_train_classes),
    y=y_train_classes
)
class_weight_dict = dict(enumerate(class_weights))
print(f"Class weights: {class_weight_dict}")

# Build ResNet50 model
print("Building ResNet50 model...")
base_model = ResNet50(weights='imagenet', include_top=False,
                      input_shape=(img_rows, img_cols, num_channel))

# Add custom top layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
predictions = Dense(len(classes_names_list), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Freeze base model
for layer in base_model.layers:
    layer.trainable = False

# Compile
model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=initial_lr),
    metrics=['accuracy']
)

print(model.summary())

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

# Callbacks
checkpoint = ModelCheckpoint(
    'best_model_resnet50.h5',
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
print("\n=== Phase 1: Training with frozen ResNet50 layers ===")
history_phase1 = model.fit(
    datagen.flow(X_train, y_train, batch_size=batch_size),
    steps_per_epoch=len(X_train) // batch_size,
    epochs=30,
    validation_data=(X_val, y_val),
    callbacks=[checkpoint, reduce_lr],
    class_weight=class_weight_dict,
    verbose=1
)

# Phase 2: Fine-tune
print("\n=== Phase 2: Fine-tuning top ResNet50 layers ===")
# Unfreeze last residual block
for layer in base_model.layers[-20:]:
    layer.trainable = True

model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=initial_lr / 10),
    metrics=['accuracy']
)

checkpoint_finetune = ModelCheckpoint(
    'best_model_resnet50_finetuned.h5',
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
model.load_weights('best_model_resnet50_finetuned.h5')

# Evaluate
print("\n=== Final Evaluation ===")
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Combine and plot histories
history_combined = {
    'accuracy': history_phase1.history['accuracy'] + history_phase2.history['accuracy'],
    'val_accuracy': history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy'],
    'loss': history_phase1.history['loss'] + history_phase2.history['loss'],
    'val_loss': history_phase1.history['val_loss'] + history_phase2.history['val_loss']
}

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history_combined['accuracy'], label='Train Accuracy', color='#44cc29')
plt.plot(history_combined['val_accuracy'], label='Val Accuracy', color='#25a2cf')
plt.axvline(x=30, color='red', linestyle='--', label='Fine-tuning starts')
plt.title('ResNet50 Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(loc='lower right')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history_combined['loss'], label='Train Loss', color='#ffcc00')
plt.plot(history_combined['val_loss'], label='Val Loss', color='#ff0037')
plt.axvline(x=30, color='red', linestyle='--', label='Fine-tuning starts')
plt.title('ResNet50 Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(loc='upper right')
plt.grid(True)

plt.tight_layout()
plt.savefig('resnet50_model_training_history.png', dpi=300)
print("\nTraining history saved to 'resnet50_model_training_history.png'")
