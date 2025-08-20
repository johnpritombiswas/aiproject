import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import glob

# Set paths
TRAIN_DATASET_PATH = 'D:\Capstone\dataset real\BraTS2020_TrainingData\MICCAI_BraTS2020_TrainingData'
modalities = ['flair', 't1', 't1ce', 't2']
scaler = MinMaxScaler()
patient_dirs = sorted(glob.glob(os.path.join(TRAIN_DATASET_PATH, 'BraTS20_Training_*')))

# How many top slices per patient to keep
slices_per_patient = 2

# Store best slices across all patients
best_slices_all = []

print(f"Scanning {len(patient_dirs)} patients...")

for patient_path in patient_dirs:
    patient_id = os.path.basename(patient_path)
    try:
        # Load mask
        mask_path = os.path.join(patient_path, f'{patient_id}_seg.nii')
        mask = nib.load(mask_path).get_fdata().astype(np.uint8)
        mask[mask == 4] = 3

        # Score all slices for this patient
        slice_scores = []
        for i in range(mask.shape[2]):
            score = np.count_nonzero(mask[:, :, i])
            if score > 0:
                slice_scores.append((i, score))

        # Sort by tumor content (descending) and take top N
        top_slices = sorted(slice_scores, key=lambda x: x[1], reverse=True)[:slices_per_patient]

        for idx, score in top_slices:
            best_slices_all.append({
                'patient_id': patient_id,
                'slice_index': idx,
                'tumor_score': score
            })

    except Exception as e:
        print(f"Error in {patient_id}: {e}")
        continue

print(f"\n✅ Total selected slices: {len(best_slices_all)}\n")

# Visualize selected slices
for entry in best_slices_all:
    patient_id = entry['patient_id']
    slice_idx = entry['slice_index']
    print(f"Patient: {patient_id} | Slice: {slice_idx} | Tumor Pixels: {entry['tumor_score']}")

    images = {}
    for mod in modalities:
        img_path = os.path.join(TRAIN_DATASET_PATH, patient_id, f'{patient_id}_{mod}.nii')
        img = nib.load(img_path).get_fdata()
        img = scaler.fit_transform(img.reshape(-1, img.shape[-1])).reshape(img.shape)
        images[mod] = img

    mask = nib.load(os.path.join(TRAIN_DATASET_PATH, patient_id, f'{patient_id}_seg.nii')).get_fdata().astype(np.uint8)
    mask[mask == 4] = 3

    plt.figure(figsize=(12, 8))
    plt.suptitle(f'{patient_id} - Slice {slice_idx} (Tumor: {entry["tumor_score"]})', fontsize=14)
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
