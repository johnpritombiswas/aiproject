# -*- coding: utf-8 -*-
"""
Created on Tue May 20 12:27:21 2025

@author: Asus
"""


"""
BRATS 2020 dataset ready for semantic segmentation. 
Code can be divided into a few parts....

#Combine 
#Changing mask pixel values (labels) from 4 to 3 (as the original labels are 0, 1, 2, 4)
#Visualize



All BraTS multimodal scans are available as NIfTI files (.nii.gz) -> commonly used medical imaging format to store brain imagin data obtained using MRI and describe different MRI settings

T1: T1-weighted, native image, sagittal or axial 2D acquisitions, with 1–6 mm slice thickness.
T1c: T1-weighted, contrast-enhanced (Gadolinium) image, with 3D acquisition and 1 mm isotropic voxel size for most patients.
T2: T2-weighted image, axial 2D acquisition, with 2–6 mm slice thickness.
FLAIR: T2-weighted FLAIR image, axial, coronal, or sagittal 2D acquisitions, 2–6 mm slice thickness.

#Note: Segmented file name in Folder 355 has a weird name. Rename it to match others.
"""


import numpy as np
import nibabel as nib
import glob
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
from tifffile import imsave

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()


TRAIN_DATASET_PATH = 'D:/Capstone/DATASET/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/'

test_image_flair=nib.load(TRAIN_DATASET_PATH + 'BraTS20_Training_010/BraTS20_Training_010_flair.nii').get_fdata()
print(test_image_flair.max())
#Scalers are applied to 1D so let us reshape and then reshape back to original shape. 
test_image_flair=scaler.fit_transform(test_image_flair.reshape(-1, test_image_flair.shape[-1])).reshape(test_image_flair.shape)


test_image_t1=nib.load(TRAIN_DATASET_PATH + 'BraTS20_Training_010/BraTS20_Training_010_t1.nii').get_fdata()
test_image_t1=scaler.fit_transform(test_image_t1.reshape(-1, test_image_t1.shape[-1])).reshape(test_image_t1.shape)

test_image_t1ce=nib.load(TRAIN_DATASET_PATH + 'BraTS20_Training_010/BraTS20_Training_010_t1ce.nii').get_fdata()
test_image_t1ce=scaler.fit_transform(test_image_t1ce.reshape(-1, test_image_t1ce.shape[-1])).reshape(test_image_t1ce.shape)

test_image_t2=nib.load(TRAIN_DATASET_PATH + 'BraTS20_Training_010/BraTS20_Training_010_t2.nii').get_fdata()
test_image_t2=scaler.fit_transform(test_image_t2.reshape(-1, test_image_t2.shape[-1])).reshape(test_image_t2.shape)

test_mask=nib.load(TRAIN_DATASET_PATH + 'BraTS20_Training_010/BraTS20_Training_010_seg.nii').get_fdata()
test_mask=test_mask.astype(np.uint8)

print(np.unique(test_mask))  #0, 1, 2, 4 (Need to reencode to 0, 1, 2, 3)
test_mask[test_mask==4] = 3  #Reassign mask values 4 to 3
print(np.unique(test_mask)) 


import random
n_slice=random.randint(0, test_mask.shape[2])

plt.figure(figsize=(12, 8))

plt.subplot(231)
plt.imshow(test_image_flair[:,:,n_slice], cmap='gray')
plt.title('Image flair')
plt.subplot(232)
plt.imshow(test_image_t1[:,:,n_slice], cmap='gray')
plt.title('Image t1')
plt.subplot(233)
plt.imshow(test_image_t1ce[:,:,n_slice], cmap='gray')
plt.title('Image t1ce')
plt.subplot(234)
plt.imshow(test_image_t2[:,:,n_slice], cmap='gray')
plt.title('Image t2')
plt.subplot(235)
plt.imshow(test_mask[:,:,n_slice])
plt.title('Mask')
plt.show()



#Flair, T1CE, annd T2 have the most information
#Combine t1ce, t2, and flair into single multichannel image

combined_x = np.stack([test_image_flair, test_image_t1ce, test_image_t2], axis=3)

#Crop to a size to be divisible by 64 so we can later extract 64x64x64 patches. 
#cropping x, y, and z
#combined_x=combined_x[24:216, 24:216, 13:141]

combined_x=combined_x[56:184, 56:184, 13:141] #Crop to 128x128x128x4

#Do the same for mask
test_mask = test_mask[56:184, 56:184, 13:141]

n_slice=random.randint(0, test_mask.shape[2])
plt.figure(figsize=(12, 8))

plt.subplot(221)
plt.imshow(combined_x[:,:,n_slice, 0], cmap='gray')
plt.title('Image flair')
plt.subplot(222)
plt.imshow(combined_x[:,:,n_slice, 1], cmap='gray')
plt.title('Image t1ce')
plt.subplot(223)
plt.imshow(combined_x[:,:,n_slice, 2], cmap='gray')
plt.title('Image t2')
plt.subplot(224)
plt.imshow(test_mask[:,:,n_slice])
plt.title('Mask')
plt.show()


from tifffile import imwrite
import numpy as np

# Save the combined image as a TIFF file
imwrite('D:/Capstone/DATASET/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/combined_030.tif', combined_x)

# Save the combined image as a NumPy array
np.save('D:/Capstone/DATASET/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/combined_030.npy', combined_x)

# Load the saved NumPy array
my_img = np.load('D:/Capstone/DATASET/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/combined_030.npy')


test_mask = to_categorical(test_mask, num_classes=4)


#Now let us apply the same as above to all the images...
#Merge channels, crop, patchify, save
#GET DATA READY =  GENERATORS OR OTHERWISE

#Keras datagenerator does not support 3d

# # # images lists harley
#t1_list = sorted(glob.glob('BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/*/*t1.nii'))
t2_list = sorted(glob.glob('D:/Capstone/DATASET/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/*/*t2.nii'))
t1ce_list = sorted(glob.glob('D:/Capstone/DATASET/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/*/*t1ce.nii'))
flair_list = sorted(glob.glob('D:/Capstone/DATASET/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/*/*flair.nii'))
mask_list = sorted(glob.glob('D:/Capstone/DATASET/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/*/*seg.nii'))

#Each volume generates 18 64x64x64x4 sub-volumes. 
#Total 369 volumes = 6642 sub volumes




import os

# Create necessary folders
base_path = 'D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_3channels'
image_path = os.path.join(base_path, 'images')
mask_path = os.path.join(base_path, 'masks')
os.makedirs(image_path, exist_ok=True)
os.makedirs(mask_path, exist_ok=True)



for img in range(len(t2_list)):   #Using t1_list as all lists are of same size
    print("Now preparing image and masks number: ", img)
      
    temp_image_t2=nib.load(t2_list[img]).get_fdata()
    temp_image_t2=scaler.fit_transform(temp_image_t2.reshape(-1, temp_image_t2.shape[-1])).reshape(temp_image_t2.shape)
   
    temp_image_t1ce=nib.load(t1ce_list[img]).get_fdata()  
    temp_image_t1ce=scaler.fit_transform(temp_image_t1ce.reshape(-1, temp_image_t1ce.shape[-1])).reshape(temp_image_t1ce.shape)
   
    temp_image_flair=nib.load(flair_list[img]).get_fdata()
    temp_image_flair=scaler.fit_transform(temp_image_flair.reshape(-1, temp_image_flair.shape[-1])).reshape(temp_image_flair.shape)
        
    temp_mask=nib.load(mask_list[img]).get_fdata()
    temp_mask=temp_mask.astype(np.uint8)
    temp_mask[temp_mask==4] = 3  #Reassign mask values 4 to 3
    #print(np.unique(temp_mask))
    
    
    temp_combined_images = np.stack([temp_image_flair, temp_image_t1ce, temp_image_t2], axis=3)
    

    temp_combined_images=temp_combined_images[56:184, 56:184, 13:141]
    temp_mask = temp_mask[56:184, 56:184, 13:141]
    
    val, counts = np.unique(temp_mask, return_counts=True)
    
    counts = np.bincount(temp_mask.flatten(), minlength=4)

    if (1 - (counts[0] / counts.sum())) > 0.06:  # at least 6% useful
        print("Save Me")
        temp_mask = to_categorical(temp_mask, num_classes=4)

        np.save(os.path.join(image_path, f'image_{img}.npy'), temp_combined_images)
        np.save(os.path.join(mask_path, f'mask_{img}.npy'), temp_mask)
    else:
        print("No useful data, I am useless")   
   

"""


pip install split-folders
"""
import splitfolders  

input_folder = 'D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_3channels/'
output_folder = 'D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_128/'

splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(.75, .25), group_prefix=None) # default values


import numpy as np
import nibabel as nib
import glob
from tqdm import tqdm

mask_list = sorted(glob.glob('D:/Capstone/DATASET/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/*/*seg.nii'))

total_counts = np.zeros(4)  # for classes 0, 1, 2, 3

for mask_path in tqdm(mask_list):
    mask = nib.load(mask_path).get_fdata().astype(np.uint8)
    mask[mask == 4] = 3  # Re-map class 4 to 3
    counts = np.bincount(mask.flatten(), minlength=4)
    total_counts += counts

# Normalize
percentages = (total_counts / total_counts.sum()) * 100

print("Voxel counts per class:")
print(f"Class 0 (background): {int(total_counts[0])} ({percentages[0]:.2f}%)")
print(f"Class 1 (necrosis): {int(total_counts[1])} ({percentages[1]:.2f}%)")
print(f"Class 2 (edema): {int(total_counts[2])} ({percentages[2]:.2f}%)")
print(f"Class 3 (enhancing tumor): {int(total_counts[3])} ({percentages[3]:.2f}%)")


import glob

mask_list = sorted(glob.glob('D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_128/train/masks/*.npy'))

print(f"Number of masks found: {len(mask_list)}")








import numpy as np
import os
from tensorflow.keras.utils import to_categorical
from keras.models import Model
from keras.layers import Input, Conv3D, MaxPooling3D, concatenate, Conv3DTranspose, Dropout
from keras.optimizers import Adam
import segmentation_models_3D as sm

def simple_unet_model(IMG_HEIGHT, IMG_WIDTH, IMG_DEPTH, IMG_CHANNELS, num_classes):
    kernel_initializer = 'he_uniform'

    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_DEPTH, IMG_CHANNELS))

    s = inputs

    c1 = Conv3D(16, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(s)
    c1 = Dropout(0.1)(c1)
    c1 = Conv3D(16, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c1)
    p1 = MaxPooling3D((2, 2, 2))(c1)

    c2 = Conv3D(32, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(p1)
    c2 = Dropout(0.1)(c2)
    c2 = Conv3D(32, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c2)
    p2 = MaxPooling3D((2, 2, 2))(c2)

    c3 = Conv3D(64, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(p2)
    c3 = Dropout(0.2)(c3)
    c3 = Conv3D(64, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c3)
    p3 = MaxPooling3D((2, 2, 2))(c3)

    c4 = Conv3D(128, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(p3)
    c4 = Dropout(0.2)(c4)
    c4 = Conv3D(128, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c4)
    p4 = MaxPooling3D((2, 2, 2))(c4)

    c5 = Conv3D(256, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(p4)
    c5 = Dropout(0.3)(c5)
    c5 = Conv3D(256, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c5)

    u6 = Conv3DTranspose(128, (2, 2, 2), strides=(2, 2, 2), padding='same')(c5)
    u6 = concatenate([u6, c4])
    c6 = Conv3D(128, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(u6)
    c6 = Dropout(0.2)(c6)
    c6 = Conv3D(128, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c6)

    u7 = Conv3DTranspose(64, (2, 2, 2), strides=(2, 2, 2), padding='same')(c6)
    u7 = concatenate([u7, c3])
    c7 = Conv3D(64, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(u7)
    c7 = Dropout(0.2)(c7)
    c7 = Conv3D(64, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c7)

    u8 = Conv3DTranspose(32, (2, 2, 2), strides=(2, 2, 2), padding='same')(c7)
    u8 = concatenate([u8, c2])
    c8 = Conv3D(32, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(u8)
    c8 = Dropout(0.1)(c8)
    c8 = Conv3D(32, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c8)

    u9 = Conv3DTranspose(16, (2, 2, 2), strides=(2, 2, 2), padding='same')(c8)
    u9 = concatenate([u9, c1])
    c9 = Conv3D(16, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(u9)
    c9 = Dropout(0.1)(c9)
    c9 = Conv3D(16, (3, 3, 3), activation='relu', kernel_initializer=kernel_initializer, padding='same')(c9)

    outputs = Conv3D(num_classes, (1, 1, 1), activation='softmax')(c9)

    model = Model(inputs=[inputs], outputs=[outputs])
    model.summary()

    return model


def load_img(img_dir, img_list):
    images = []
    for image_name in img_list:
        if image_name.endswith('.npy'):
            image = np.load(os.path.join(img_dir, image_name)).astype(np.float32)
            images.append(image)
    images = np.array(images)
    return images


def imageLoader(img_dir, img_list, mask_dir, mask_list, batch_size):
    L = len(img_list)
    while True:
        batch_start = 0
        batch_end = batch_size
        while batch_start < L:
            limit = min(batch_end, L)

            X = load_img(img_dir, img_list[batch_start:limit])
            Y_raw = load_img(mask_dir, mask_list[batch_start:limit])

            # Check if masks already have last dim 4 (one-hot)
            if Y_raw.ndim == 5 and Y_raw.shape[-1] == 4:
                Y = Y_raw
            else:
                Y = to_categorical(Y_raw, num_classes=4)

            yield (X, Y)

            batch_start += batch_size
            batch_end += batch_size

if __name__ == '__main__':
    train_img_dir = "D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_128/train/images/"
    train_mask_dir = "D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_128/train/masks/"

    val_img_dir = "D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_128/val/images/"
    val_mask_dir = "D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_128/val/masks/"

    train_img_list = sorted(os.listdir(train_img_dir))
    train_mask_list = sorted(os.listdir(train_mask_dir))

    val_img_list = sorted(os.listdir(val_img_dir))
    val_mask_list = sorted(os.listdir(val_mask_dir))

    batch_size = 2

    train_img_datagen = imageLoader(train_img_dir, train_img_list, train_mask_dir, train_mask_list, batch_size)
    val_img_datagen = imageLoader(val_img_dir, val_img_list, val_mask_dir, val_mask_list, batch_size)
    
    

    

    wt0, wt1, wt2, wt3 = 0.022, 0.303, 0.237, 0.438

    dice_loss = sm.losses.DiceLoss(class_weights=np.array([wt0, wt1, wt2, wt3]))
    focal_loss = sm.losses.CategoricalFocalLoss()
    total_loss = dice_loss + focal_loss

    metrics = ['accuracy', sm.metrics.IOUScore(threshold=0.5)]

    LR = 0.0001
    optim = Adam(LR)

    model = simple_unet_model(128, 128, 128, 3, 4)
    model.compile(optimizer=optim, loss=total_loss, metrics=metrics)

    steps_per_epoch = len(train_img_list) // batch_size
    val_steps_per_epoch = len(val_img_list) // batch_size

    history = model.fit(
        train_img_datagen,
        steps_per_epoch=steps_per_epoch,
        epochs=10,
        validation_data=val_img_datagen,
        validation_steps=val_steps_per_epoch
    )

    model.save('D:/Capstone/Datasets/BraTS2020_TrainingData/brats_3d.hdf5')


#plot the training and validation IoU and loss at each epoch
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs = range(1, len(loss) + 1)
plt.plot(epochs, loss, 'y', label='Training loss')
plt.plot(epochs, val_loss, 'r', label='Validation loss')
plt.title('Training and validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

plt.plot(epochs, acc, 'y', label='Training accuracy')
plt.plot(epochs, val_acc, 'r', label='Validation accuracy')
plt.title('Training and validation accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()


from keras.models import load_model


import numpy as np
import os
from keras.models import load_model
import matplotlib.pyplot as plt


val_img_dir = "D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_128/val/images/"
val_mask_dir = "D:/Capstone/DATASET/BraTS2020_TrainingData/input_data_128/val/masks/"

# Load trained model without compiling (for prediction only)
model_path = 'D:/Capstone/Datasets/BraTS2020_TrainingData/brats_3d.hdf5'
my_model = load_model(model_path, compile=False)

# Choose image number to test
img_num =39

# Load test image and mask (numpy arrays)
test_img = np.load(os.path.join(val_img_dir, f"image_{img_num}.npy"))
test_mask = np.load(os.path.join(val_mask_dir, f"mask_{img_num}.npy"))


test_mask_argmax = np.argmax(test_mask, axis=3)


test_img_input = np.expand_dims(test_img, axis=0)  # shape: (1, 128, 128, 128, 3)

# Predict segmentation
test_prediction = my_model.predict(test_img_input)  # shape: (1, 128, 128, 128, 4)

# Convert prediction to class indices (H, W, D)
test_prediction_argmax = np.argmax(test_prediction, axis=4)[0, :, :, :]

n_slice = 26
plt.figure(figsize=(12, 8))

plt.subplot(1, 3, 1)
plt.title('Test Image (T1CE channel)')
plt.imshow(test_img[:, :, n_slice, 1], cmap='gray')  # channel index 1 = T1CE
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title('Ground Truth Mask')
plt.imshow(test_mask_argmax[:, :, n_slice])
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title('Predicted Mask')
plt.imshow(test_prediction_argmax[:, :, n_slice])
plt.axis('off')
plt.show()

'''
for i in range(4):  # Assuming 4 classes
    plt.figure()
    plt.imshow(test_prediction[0, :, :, :, i], cmap='gray')
    plt.title(f'Raw Prediction for Class {i}')
    plt.axis('off')
    plt.show()
    
    '''

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import seaborn as sns
import pandas as pd

# Flatten ground truth and predictions
y_true_flat = test_mask_argmax.flatten()
y_pred_flat = test_prediction_argmax.flatten()

# =============================
# Confusion Matrix
# =============================
cm = confusion_matrix(y_true_flat, y_pred_flat)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[0, 1, 2, 3], yticklabels=[0, 1, 2, 3])
plt.title('Confusion Matrix')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.show()

# =============================
# Classification Report
# =============================
#print("\nClassification Report:\n")
#print(classification_report(y_true_flat, y_pred_flat, target_names=["Background", "Class 1", "Class 2", "Class 3"]))

# =============================
# ROC-AUC Curve
# =============================
# One-hot encode true and predicted masks
from sklearn.preprocessing import label_binarize

y_true_bin = label_binarize(y_true_flat, classes=[0, 1, 2, 3])
y_pred_bin = label_binarize(y_pred_flat, classes=[0, 1, 2, 3])

fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(4):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_bin[:, i])
    roc_auc[i] = roc_auc_score(y_true_bin[:, i], y_pred_bin[:, i])

plt.figure(figsize=(8, 6))
for i in range(4):
    plt.plot(fpr[i], tpr[i], label=f'Class {i} AUC = {roc_auc[i]:.2f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC-AUC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True)
plt.show()

# =============================
# Summary Table
# =============================
# Precision, Recall, F1, Support
report = classification_report(y_true_flat, y_pred_flat, output_dict=True)
df_report = pd.DataFrame(report).transpose()
summary_table = df_report[['precision', 'recall', 'f1-score', 'support']].iloc[:-1]

# Round for display
summary_table_rounded = summary_table.round(3)
print("\nSummary Table:\n")
print(summary_table_rounded)

# Plot Summary Table
plt.figure(figsize=(8, 3))
sns.heatmap(summary_table_rounded, annot=True, cmap="Greens", fmt=".3f")
plt.title("Model Performance Summary")
plt.yticks(rotation=0)
plt.show()




def dice_score_per_class(y_true, y_pred, num_classes=4):
    dice_scores = {}
    for i in range(num_classes):
        y_true_i = (y_true == i).astype(np.uint8)
        y_pred_i = (y_pred == i).astype(np.uint8)

        intersection = np.sum(y_true_i * y_pred_i)
        union = np.sum(y_true_i) + np.sum(y_pred_i)

        dice = (2. * intersection) / (union + 1e-6)  # epsilon to avoid zero division
        dice_scores[f'Class {i}'] = round(dice, 4)

    return dice_scores

# Calculate and print dice scores
dice_results = dice_score_per_class(test_mask_argmax, test_prediction_argmax)
print("Dice Coefficient per Class:")
for class_name, dice_value in dice_results.items():
    print(f"{class_name}: {dice_value}")


plt.figure(figsize=(6, 4))
plt.bar(dice_results.keys(), dice_results.values(), color='purple')
plt.title("Dice Coefficient per Class")
plt.ylabel("Dice Score")
plt.ylim(0, 1)
plt.grid(axis='y')
plt.show()



# Count mismatched pixels
mismatches = np.sum(test_mask_argmax != test_prediction_argmax)

# Total pixels in one 3D volume
total_voxels = np.prod(test_mask_argmax.shape)

