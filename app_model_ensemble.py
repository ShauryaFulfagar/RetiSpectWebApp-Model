"""
Ensemble Model Approach
This script creates an ensemble by combining predictions from multiple models.
Ensemble methods often achieve higher accuracy than individual models.
"""

import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from keras.preprocessing.image import ImageDataGenerator
from keras.applications.vgg16 import VGG16
from keras.applications.resnet50 import ResNet50
from keras.applications.inception_v3 import InceptionV3, preprocess_input as inception_preprocess
from keras.applications.vgg16 import preprocess_input as vgg_preprocess
from keras.applications.resnet50 import preprocess_input as resnet_preprocess
from keras.models import Model
from keras.layers import Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, Input, Average
from keras.optimizers import Adam
from keras.utils import to_categorical
from keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from keras.regularizers import l2
import matplotlib.pyplot as plt

# Configuration
PATH = "./dataset"
img_rows, img_cols = 224, 224
num_channel = 3
num_epoch = 50
batch_size = 16  # Smaller batch for ensemble
initial_lr = 0.0001

# Load data
print("Loading dataset...")
data_dir_list = os.listdir(PATH)
img_data_list = []
classes_names_list = []
target_column = []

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

# Shuffle and split
img_data, target_column_onehot, target_column_encoded = shuffle(
    img_data, target_column_onehot, target_column_encoded, random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    img_data, target_column_onehot, test_size=0.2, random_state=42, stratify=target_column_encoded
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Test samples: {len(X_test)}")


def create_model(base_model_func, preprocess_func, name):
    """Create a model with given base architecture"""
    # Preprocess data
    X_train_prep = preprocess_func(X_train.copy())
    X_val_prep = preprocess_func(X_val.copy())
    X_test_prep = preprocess_func(X_test.copy())
    
    # Build model
    base = base_model_func(weights='imagenet', include_top=False,
                           input_shape=(img_rows, img_cols, num_channel))
    
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    predictions = Dense(len(classes_names_list), activation='softmax')(x)
    
    model = Model(inputs=base.input, outputs=predictions)
    
    # Freeze base
    for layer in base.layers:
        layer.trainable = False
    
    # Compile
    model.compile(
        loss='categorical_crossentropy',
        optimizer=Adam(lr=initial_lr),
        metrics=['accuracy']
    )
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        f'best_model_ensemble_{name}.h5',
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
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    # Data augmentation
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest'
    )
    
    print(f"\n=== Training {name} model ===")
    history = model.fit(
        datagen.flow(X_train_prep, y_train, batch_size=batch_size),
        steps_per_epoch=len(X_train_prep) // batch_size,
        epochs=num_epoch,
        validation_data=(X_val_prep, y_val),
        callbacks=[checkpoint, reduce_lr, early_stop],
        verbose=1
    )
    
    # Load best weights
    model.load_weights(f'best_model_ensemble_{name}.h5')
    
    # Evaluate
    test_loss, test_accuracy = model.evaluate(X_test_prep, y_test, verbose=0)
    print(f"{name} Test Accuracy: {test_accuracy * 100:.2f}%")
    
    return model, X_test_prep, history


# Train individual models
print("\n" + "="*50)
print("Training Ensemble Models")
print("="*50)

vgg_model, X_test_vgg, history_vgg = create_model(VGG16, vgg_preprocess, 'vgg16')
resnet_model, X_test_resnet, history_resnet = create_model(ResNet50, resnet_preprocess, 'resnet50')

# Ensemble predictions
print("\n=== Ensemble Evaluation ===")
vgg_pred = vgg_model.predict(X_test_vgg, verbose=0)
resnet_pred = resnet_model.predict(X_test_resnet, verbose=0)

# Average predictions
ensemble_pred = (vgg_pred + resnet_pred) / 2
ensemble_classes = np.argmax(ensemble_pred, axis=1)
true_classes = np.argmax(y_test, axis=1)

# Calculate ensemble accuracy
ensemble_accuracy = np.mean(ensemble_classes == true_classes)
print(f"Ensemble Test Accuracy: {ensemble_accuracy * 100:.2f}%")

# Voting ensemble (take majority vote)
vgg_classes = np.argmax(vgg_pred, axis=1)
resnet_classes = np.argmax(resnet_pred, axis=1)

# Simple voting
voting_pred = []
for v, r in zip(vgg_classes, resnet_classes):
    if v == r:
        voting_pred.append(v)
    else:
        # Use the model with higher confidence
        v_conf = np.max(vgg_pred[len(voting_pred)])
        r_conf = np.max(resnet_pred[len(voting_pred)])
        voting_pred.append(v if v_conf > r_conf else r)

voting_accuracy = np.mean(np.array(voting_pred) == true_classes)
print(f"Voting Ensemble Test Accuracy: {voting_accuracy * 100:.2f}%")

# Plot comparison
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(history_vgg.history['accuracy'], label='Train', color='#44cc29')
plt.plot(history_vgg.history['val_accuracy'], label='Val', color='#25a2cf')
plt.title('VGG16 Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 2)
plt.plot(history_resnet.history['accuracy'], label='Train', color='#44cc29')
plt.plot(history_resnet.history['val_accuracy'], label='Val', color='#25a2cf')
plt.title('ResNet50 Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 3)
models = ['VGG16', 'ResNet50', 'Ensemble\n(Average)', 'Ensemble\n(Voting)']
accuracies = [
    np.max(history_vgg.history['val_accuracy']) * 100,
    np.max(history_resnet.history['val_accuracy']) * 100,
    ensemble_accuracy * 100,
    voting_accuracy * 100
]
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
bars = plt.bar(models, accuracies, color=colors)
plt.title('Model Comparison')
plt.ylabel('Accuracy (%)')
plt.ylim([0, 100])
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}%', ha='center', va='bottom')
plt.grid(True, axis='y')

plt.tight_layout()
plt.savefig('ensemble_model_comparison.png', dpi=300)
print("\nComparison plot saved to 'ensemble_model_comparison.png'")

# Save results summary
with open('ensemble_results.txt', 'w') as f:
    f.write("Ensemble Model Results\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"VGG16 Best Val Accuracy: {np.max(history_vgg.history['val_accuracy']) * 100:.2f}%\n")
    f.write(f"ResNet50 Best Val Accuracy: {np.max(history_resnet.history['val_accuracy']) * 100:.2f}%\n")
    f.write(f"Ensemble (Average) Test Accuracy: {ensemble_accuracy * 100:.2f}%\n")
    f.write(f"Ensemble (Voting) Test Accuracy: {voting_accuracy * 100:.2f}%\n")

print("\nResults saved to 'ensemble_results.txt'")
