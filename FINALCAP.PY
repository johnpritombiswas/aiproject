import os
import numpy as np
import nibabel as nib
import random
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical, Sequence
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import backend as K

# --- Step 1: Data Preprocessing ------------------------------

scaler = MinMaxScaler()

TRAIN_DATASET_PATH = 'D:/Capstone/DATASET/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/'

# Directories for saving preprocessed data
BASE_PATH = 'D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_3channels'
IMAGE_PATH = os.path.join(BASE_PATH, 'images')
MASK_PATH = os.path.join(BASE_PATH, 'masks')
os.makedirs(IMAGE_PATH, exist_ok=True)
os.makedirs(MASK_PATH, exist_ok=True)

def preprocess_and_save_data():
    # Gather file lists
    t2_list = sorted(os.path.join(TRAIN_DATASET_PATH, d, f) 
                     for d in os.listdir(TRAIN_DATASET_PATH) 
                     for f in os.listdir(os.path.join(TRAIN_DATASET_PATH, d)) if f.endswith('t2.nii'))
    t1ce_list = sorted(os.path.join(TRAIN_DATASET_PATH, d, f) 
                       for d in os.listdir(TRAIN_DATASET_PATH) 
                       for f in os.listdir(os.path.join(TRAIN_DATASET_PATH, d)) if f.endswith('t1ce.nii'))
    flair_list = sorted(os.path.join(TRAIN_DATASET_PATH, d, f) 
                        for d in os.listdir(TRAIN_DATASET_PATH) 
                        for f in os.listdir(os.path.join(TRAIN_DATASET_PATH, d)) if f.endswith('flair.nii'))
    mask_list = sorted(os.path.join(TRAIN_DATASET_PATH, d, f) 
                       for d in os.listdir(TRAIN_DATASET_PATH) 
                       for f in os.listdir(os.path.join(TRAIN_DATASET_PATH, d)) if f.endswith('seg.nii'))

    for i in range(len(t2_list)):
        print(f"Preprocessing volume {i+1}/{len(t2_list)}")

        # Load and scale each modality
        temp_image_t2 = nib.load(t2_list[i]).get_fdata()
        temp_image_t2 = scaler.fit_transform(temp_image_t2.reshape(-1, 1)).reshape(temp_image_t2.shape)

        temp_image_t1ce = nib.load(t1ce_list[i]).get_fdata()
        temp_image_t1ce = scaler.fit_transform(temp_image_t1ce.reshape(-1, 1)).reshape(temp_image_t1ce.shape)

        temp_image_flair = nib.load(flair_list[i]).get_fdata()
        temp_image_flair = scaler.fit_transform(temp_image_flair.reshape(-1, 1)).reshape(temp_image_flair.shape)

        temp_mask = nib.load(mask_list[i]).get_fdata().astype(np.uint8)
        temp_mask[temp_mask == 4] = 3  # Reassign mask label 4 to 3

        # Combine channels (flair, t1ce, t2)
        temp_combined_images = np.stack([temp_image_flair, temp_image_t1ce, temp_image_t2], axis=3)

        # Crop to 128x128x128 (example coordinates based on your earlier code)
        temp_combined_images = temp_combined_images[56:184, 56:184, 13:141]
        temp_mask = temp_mask[56:184, 56:184, 13:141]

        # Count annotated (non-background) voxels proportion
        counts = np.bincount(temp_mask.flatten(), minlength=4)
        ratio_annotated = 1 - (counts[0] / counts.sum())  # percentage of non-background

        if ratio_annotated > 0.02:  # keep volumes with at least 2% annotation
            print(f"Saving volume {i} with annotation ratio {ratio_annotated:.4f}")
            temp_mask_cat = to_categorical(temp_mask, num_classes=4)

            np.save(os.path.join(IMAGE_PATH, f'image_{i}.npy'), temp_combined_images)
            np.save(os.path.join(MASK_PATH, f'mask_{i}.npy'), temp_mask_cat)
        else:
            print(f"Skipping volume {i} due to insufficient annotation ({ratio_annotated:.4f})")

# Uncomment to run preprocessing (only run once or when dataset changes)
# preprocess_and_save_data()

# --- Step 2: Custom Data Generator ----------------------------

class NumpyDataGenerator(Sequence):
    def __init__(self, image_filenames, mask_filenames, batch_size=1, shuffle=True):
        self.image_filenames = image_filenames
        self.mask_filenames = mask_filenames
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.image_filenames) / self.batch_size))

    def __getitem__(self, index):
        batch_images = self.image_filenames[index * self.batch_size:(index + 1) * self.batch_size]
        batch_masks = self.mask_filenames[index * self.batch_size:(index + 1) * self.batch_size]

        X, y = self.__data_generation(batch_images, batch_masks)
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            temp = list(zip(self.image_filenames, self.mask_filenames))
            random.shuffle(temp)
            self.image_filenames, self.mask_filenames = zip(*temp)

    def __data_generation(self, batch_images, batch_masks):
        X = []
        y = []
        for img_path, mask_path in zip(batch_images, batch_masks):
            img = np.load(img_path)
            mask = np.load(mask_path)
            X.append(img)
            y.append(mask)

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)
        return X, y

# --- Step 3: Define 3D U-Net model -----------------------------

def conv_block(inputs, n_filters, kernel_size=3, dropout=0.3):
    x = layers.Conv3D(n_filters, kernel_size, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv3D(n_filters, kernel_size, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    if dropout > 0:
        x = layers.SpatialDropout3D(dropout)(x)
    return x

def encoder_block(inputs, n_filters):
    x = conv_block(inputs, n_filters)
    p = layers.MaxPooling3D((2, 2, 2))(x)
    return x, p

def decoder_block(inputs, skip_features, n_filters):
    x = layers.Conv3DTranspose(n_filters, (2, 2, 2), strides=(2, 2, 2), padding='same')(inputs)
    x = layers.Concatenate()([x, skip_features])
    x = conv_block(x, n_filters)
    return x

def build_3d_unet(input_shape, n_classes):
    inputs = layers.Input(input_shape)

    s1, p1 = encoder_block(inputs, 32)
    s2, p2 = encoder_block(p1, 64)
    s3, p3 = encoder_block(p2, 128)
    s4, p4 = encoder_block(p3, 256)

    b1 = conv_block(p4, 512)

    d1 = decoder_block(b1, s4, 256)
    d2 = decoder_block(d1, s3, 128)
    d3 = decoder_block(d2, s2, 64)
    d4 = decoder_block(d3, s1, 32)

    outputs = layers.Conv3D(n_classes, 1, activation='softmax')(d4)

    model = models.Model(inputs, outputs, name='3D_U-Net')
    return model

# --- Step 4: Weighted Categorical Crossentropy for Class Imbalance --

def weighted_categorical_crossentropy(weights):
    weights = K.variable(weights)
    def loss(y_true, y_pred):
        # Clip predictions to avoid log(0) error
        y_pred = K.clip(y_pred, K.epsilon(), 1 - K.epsilon())
        loss = y_true * K.log(y_pred) * weights
        loss = -K.sum(loss, -1)
        return loss
    return loss

# --- Step 5: Training and Prediction -----------------------------

def train_model():
    # Prepare dataset lists
    image_dir = IMAGE_PATH
    mask_dir = MASK_PATH

    all_images = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.npy')])
    all_masks  = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith('.npy')])

    # Split train/validation (75/25)
    split_idx = int(len(all_images)*0.75)
    train_images = all_images[:split_idx]
    train_masks = all_masks[:split_idx]
    val_images = all_images[split_idx:]
    val_masks = all_masks[split_idx:]

    batch_size = 2  # tune this based on memory
    train_gen = NumpyDataGenerator(train_images, train_masks, batch_size=batch_size, shuffle=True)
    val_gen = NumpyDataGenerator(val_images, val_masks, batch_size=batch_size, shuffle=False)

    # Calculate class weights from training masks
    total_counts = np.zeros(4)
    for mask_path in train_masks:
        mask = np.load(mask_path)
        # masks are one hot encoded, sum over spatial dims
        counts = np.sum(mask, axis=(0,1,2))
        total_counts += counts

    class_weights = total_counts.sum() / (4 * total_counts)
    print("Class weights:", class_weights)

    # Build model
    input_shape = (128,128,128,3)
    num_classes = 4
    model = build_3d_unet(input_shape, num_classes)
    model.summary()

    loss_fn = weighted_categorical_crossentropy(class_weights)
    model.compile(optimizer='adam', loss=loss_fn, metrics=['accuracy'])

    # Train
    epochs = 30
    model.fit(train_gen, validation_data=val_gen, epochs=epochs)

    # Save model
    model.save('3d_unet_brats2020.h5')
    print("Model saved to 3d_unet_brats2020.h5")
    return model, val_gen

def plot_prediction(model, val_gen, sample_idx=0):
    X, y_true = val_gen[sample_idx]
    y_pred = model.predict(X)
    # Pick middle slice for visualization
    mid_slice = 64

    fig, axes = plt.subplots(1, 3, figsize=(18,6))
    axes[0].imshow(X[0,:,:,mid_slice,0], cmap='gray')
    axes[0].set_title('Flair (channel 0)')

    axes[1].imshow(np.argmax(y_true[0,:,:,mid_slice,:], axis=-1), cmap='jet', alpha=0.6)
    axes[1].set_title('Ground Truth')

    axes[2].imshow(np.argmax(y_pred[0,:,:,mid_slice,:], axis=-1), cmap='jet', alpha=0.6)
    axes[2].set_title('Prediction')
    plt.show()

if __name__ == "__main__":
    # Uncomment to preprocess data first if needed
    # preprocess_and_save_data()

    # Train model (make sure preprocessing is done before)
    model, val_gen = train_model()

    # Plot prediction for a sample validation image
    plot_prediction(model, val_gen, sample_idx=0)

