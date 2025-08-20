import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import glob

# Set paths
TRAIN_DATASET_PATH = 'D:/Capstone/dataset/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/'

modalities = ['flair', 't1', 't1ce', 't2']
scaler = MinMaxScaler()
patient_dirs = sorted(glob.glob(os.path.join(TRAIN_DATASET_PATH, 'BraTS20_Training_*')))

# Collect all slices with their tumor pixel counts
all_slices = []

print(f"Scanning {len(patient_dirs)} patients...")

for patient_path in patient_dirs:
    patient_id = os.path.basename(patient_path)
    try:
        # Load segmentation mask
        mask_path = os.path.join(patient_path, f'{patient_id}_seg.nii')
        mask = nib.load(mask_path).get_fdata().astype(np.uint8)
        mask[mask == 4] = 3

        # For each slice, count tumor pixels
        for i in range(mask.shape[2]):
            tumor_score = np.count_nonzero(mask[:, :, i])
            if tumor_score > 0:
                all_slices.append({
                    'patient_id': patient_id,
                    'slice_index': i,
                    'tumor_score': tumor_score
                })
    except Exception as e:
        print(f"Error processing {patient_id}: {e}")
        continue

# Sort slices by tumor_score in descending order and take top 30
top_slices = sorted(all_slices, key=lambda x: x['tumor_score'], reverse=True)[:30]

print(f"\n Selected top {len(top_slices)} slices with most tumor pixels.\n")

# Visualize or save these 30 slices
for entry in top_slices:
    patient_id = entry['patient_id']
    slice_idx = entry['slice_index']
    print(f"Showing: {patient_id} - Slice {slice_idx} (Tumor pixels: {entry['tumor_score']})")

    # Load all modalities
    images = {}
    for mod in modalities:
        mod_path = os.path.join(TRAIN_DATASET_PATH, patient_id, f'{patient_id}_{mod}.nii')
        img = nib.load(mod_path).get_fdata()
        img = scaler.fit_transform(img.reshape(-1, img.shape[-1])).reshape(img.shape)
        images[mod] = img

    # Load the mask again
    mask_path = os.path.join(TRAIN_DATASET_PATH, patient_id, f'{patient_id}_seg.nii')
    mask = nib.load(mask_path).get_fdata().astype(np.uint8)
    mask[mask == 4] = 3

    # Visualize
    plt.figure(figsize=(12, 8))
    plt.suptitle(f'{patient_id} - Slice {slice_idx} (Tumor pixels: {entry["tumor_score"]})', fontsize=16)
    for idx, mod in enumerate(modalities):
        plt.subplot(2, 3, idx + 1)
        plt.imshow(images[mod][:, :, slice_idx], cmap='gray')
        plt.title(mod)
        plt.axis('off')
    plt.subplot(2, 3, 5)
    plt.imshow(mask[:, :, slice_idx])
    plt.title('Mask')
    plt.axis('off')
    plt.tight_layout()
    plt.show()






import os
import numpy as np
import nibabel as nib
from sklearn.preprocessing import MinMaxScaler
from tifffile import imwrite
import cv2

OUTPUT_IMG_PATH = 'D:\Capstone\dataset\BraTS2020_TrainingData\input_data_128\images'
OUTPUT_MASK_PATH = 'D:\Capstone\dataset\BraTS2020_TrainingData\input_data_128\masks'
os.makedirs(OUTPUT_IMG_PATH, exist_ok=True)
os.makedirs(OUTPUT_MASK_PATH, exist_ok=True)

CROP_SIZE = 128
MODALITIES_TO_USE = ['flair', 't1ce', 't2']  # Excluding 't1'
scaler = MinMaxScaler()

def crop_center(volume, center_slice, crop_size=128):
    """Crops a 3D patch centered on a given slice index along axis=2 (depth)."""
    h, w, d = volume.shape
    z_start = max(0, center_slice - crop_size // 2)
    z_end = min(d, center_slice + crop_size // 2)
    
    x_start = (h - crop_size) // 2
    y_start = (w - crop_size) // 2

    # Pad if needed
    vol_crop = volume[x_start:x_start + crop_size, y_start:y_start + crop_size, z_start:z_end]

    # Pad depth if less than required
    if vol_crop.shape[-1] < crop_size:
        pad_width = crop_size - vol_crop.shape[-1]
        vol_crop = np.pad(vol_crop, ((0,0), (0,0), (0,pad_width)), mode='constant')

    return vol_crop

for idx, entry in enumerate(top_slices):
    patient_id = entry['patient_id']
    slice_idx = entry['slice_index']

    # Load modalities and stack
    channels = []
    for mod in MODALITIES_TO_USE:
        mod_path = os.path.join(TRAIN_DATASET_PATH, patient_id, f'{patient_id}_{mod}.nii')
        vol = nib.load(mod_path).get_fdata()
        vol = scaler.fit_transform(vol.reshape(-1, vol.shape[-1])).reshape(vol.shape)
        cropped_vol = crop_center(vol, slice_idx, crop_size=CROP_SIZE)
        channels.append(cropped_vol)
    
    # Stack to get shape: (128, 128, 128, 3)
    combined_image = np.stack(channels, axis=-1)

    # Load and crop mask
    mask_path = os.path.join(TRAIN_DATASET_PATH, patient_id, f'{patient_id}_seg.nii')
    mask = nib.load(mask_path).get_fdata().astype(np.uint8)
    mask[mask == 4] = 3
    cropped_mask = crop_center(mask, slice_idx, crop_size=CROP_SIZE)

    # Save as .npy
    np.save(os.path.join(OUTPUT_IMG_PATH, f'{patient_id}_slice{slice_idx}_image.npy'), combined_image)
    np.save(os.path.join(OUTPUT_MASK_PATH, f'{patient_id}_slice{slice_idx}_mask.npy'), cropped_mask)

    # (Optional) Save as .tif for inspection
    imwrite(os.path.join(OUTPUT_IMG_PATH, f'{patient_id}_slice{slice_idx}_image.tif'),
            (combined_image * 255).astype(np.uint8))
    imwrite(os.path.join(OUTPUT_MASK_PATH, f'{patient_id}_slice{slice_idx}_mask.tif'),
            (cropped_mask).astype(np.uint8))

    print(f"[{idx+1}/30] Saved {patient_id} slice {slice_idx}")
    
    
    
    
    
    
    
    
    
import os
import glob
import numpy as np
import splitfolders
from collections import Counter
import matplotlib.pyplot as plt

# Input directories
base_dir = 'D:\Capstone\dataset\BraTS2020_TrainingData\input_data_128/'
img_dir = os.path.join(base_dir, 'images')
mask_dir = os.path.join(base_dir, 'masks')

# Output split folder
split_output_dir = os.path.join(base_dir, 'split')
if os.path.exists(split_output_dir) is False:
    os.makedirs(split_output_dir)

# --- Step 1: Train/Val Split ---
print("Splitting dataset into train/val...")
splitfolders.ratio(base_dir, output=split_output_dir, seed=42, ratio=(0.8, 0.2), group_prefix=None, move=False)
print("Split complete.\n")

# --- Step 2: Voxel Count for All Masks ---
print("Calculating voxel class distribution...")

mask_paths = glob.glob(os.path.join(mask_dir, '*.npy'))

# Initialize class counter
voxel_counter = Counter()
total_voxels = 0

for mask_file in mask_paths:
    mask = np.load(mask_file)
    unique, counts = np.unique(mask, return_counts=True)
    voxel_dict = dict(zip(unique, counts))
    voxel_counter.update(voxel_dict)
    total_voxels += mask.size

# Ensure all 4 classes present
total_counts = np.array([voxel_counter.get(i, 0) for i in range(4)])
percentages = 100.0 * total_counts / total_voxels

# --- Step 3: Print Results ---
print("Voxel counts per class:")
class_names = ['Background (0)', 'Necrosis (1)', 'Edema (2)', 'Enhancing Tumor (3)']
for i, name in enumerate(class_names):
    print(f"{name}: {total_counts[i]} voxels ({percentages[i]:.2f}%)")

# --- Step 4: Plot Bar Chart ---
plt.figure(figsize=(8, 6))
plt.bar(class_names, total_counts, color=['gray', 'red', 'orange', 'purple'])
plt.title("Voxel Distribution per Class")
plt.ylabel("Voxel Count")
plt.xticks(rotation=20)
for i, v in enumerate(total_counts):
    plt.text(i, v + max(total_counts)*0.01, str(v), ha='center')
plt.tight_layout()
plt.show()
  
    
