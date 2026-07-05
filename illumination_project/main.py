import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# ==========================================
# ADVANCED 11D FEATURE EXTRACTION
# ==========================================
def extract_advanced_11d_features(image):
    img_float = image.astype(float)
    mean = np.mean(img_float)
    std = np.std(img_float) + 1e-5

    hist = np.histogram(image, bins=256, range=(0, 256))[0]
    hist = hist / (hist.sum() + 1e-5)
    entropy = -np.sum(hist * np.log2(hist + 1e-5))
    sharpness = cv2.Laplacian(image, cv2.CV_64F).var()
    edges = cv2.Canny(image, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size

    skewness = np.mean(((img_float - mean) / std) ** 3)
    kurtosis = np.mean(((img_float - mean) / std) ** 4) - 3.0

    min_val, max_val, _, _ = cv2.minMaxLoc(image)
    michelson_contrast = (max_val - min_val) / (max_val + min_val + 1e-5)

    diff = (img_float[:, 2:] - img_float[:, :-2]) ** 2
    brenner_score = np.mean(diff)

    local_blur = cv2.GaussianBlur(image, (5, 5), 0).astype(float)
    grain_residual = img_float - local_blur
    rms_granularity = np.sqrt(np.mean(grain_residual ** 2))

    # 11D Token Vector Component Calculation
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad_score = np.mean(sobel_x**2 + sobel_y**2)

    return [mean, std, entropy, sharpness, edge_density, skewness, kurtosis, michelson_contrast, brenner_score, rms_granularity, tenengrad_score]


def compute_adaptive_integrity(image):
    height, width = image.shape
    total_pixels = width * height
    res_score = min(100.0, (total_pixels / 300000.0) * 100.0)
    sharpness_val = cv2.Laplacian(image, cv2.CV_64F).var()
    sharp_score = min(100.0, (sharpness_val / 300.0) * 100.0)
    return round((res_score * 0.35) + (sharp_score * 0.65), 1)


# ==========================================
# INITIALIZE CLASSIFIER MATRIX
# ==========================================
X = []
y = []
dataset_path = "dataset"

if not os.path.exists(dataset_path):
    print(f"❌ Missing dataset directory path: {dataset_path}")
    exit()

for label in ["bad", "good"]:
    folder = os.path.join(dataset_path, label)
    if not os.path.exists(folder):
        print(f"❌ Missing categorical directory configuration: {folder}")
        exit()

    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        img_data = cv2.imread(img_path, 0)
        if img_data is None:
            continue
        X.append(extract_advanced_11d_features(img_data))
        y.append(0 if label == "bad" else 1)

print("✅ Dataset processed completely:", len(X), "images parsed.")

if len(X) < 2 or len(set(y)) < 2:
    print("❌ Error: Add target training images matching baseline profiles inside dataset folders.")
    exit()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"🎯 11D Ensemble Framework Standup Accuracy: {round(acc * 100, 2)}%")

Tk().withdraw()
file_path = askopenfilename(title="Select Operational Core Target Matrix Asset")
if file_path == "":
    print("❌ Selection aborted.")
    exit()

img = cv2.imread(file_path, 0)
if img is None:
    print("❌ Error parsing selected asset framework matrix payload data.")
    exit()


# ==========================================
# TRI-STAGE PREMIUM HYBRID RESTORATION
# ==========================================
img_log = np.log1p(np.array(img, dtype="float"))
fft = np.fft.fft2(img_log)
fft_shift = np.fft.fftshift(fft)

rows, cols = img.shape
crow, ccol = rows // 2, cols // 2
gamma_L, gamma_H, D0, c = 0.45, 1.40, 40.0, 1.0

Y, X_grid = np.ogrid[:rows, :cols]
distance_sq = (Y - crow) ** 2 + (X_grid - ccol) ** 2
gaussian_highpass = 1.0 - np.exp(-c * (distance_sq / (D0 ** 2)))
mask = (gamma_H - gamma_L) * gaussian_highpass + gamma_L

filtered = fft_shift * mask
fft_ifft = np.fft.ifftshift(filtered)
img_back = np.fft.ifft2(fft_ifft)
img_exp = np.exp(np.real(img_back)) - 1

img_homomorphic = cv2.normalize(img_exp, None, 0, 255, cv2.NORM_MINMAX)
img_homomorphic = np.uint8(img_homomorphic)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
img_spatial = clahe.apply(img_homomorphic)

img_final = cv2.bilateralFilter(img_spatial, d=7, sigmaColor=35, sigmaSpace=35)


# ==========================================
# EVALUATION & METRICS GRAPH PRINTING
# ==========================================
orig_features = extract_advanced_11d_features(img)
enh_features = extract_advanced_11d_features(img_final)

integrity_orig = compute_adaptive_integrity(img)
integrity_enh = compute_adaptive_integrity(img_final)

orig_pred = model.predict([orig_features])[0]
enh_pred = model.predict([enh_features])[0]

print("\n--- OPERATIONAL COVARIANCE MANIFEST DATA ---")
print(f"Raw Input Array Integrity Score  : {integrity_orig}%")
print(f"Restored Output Array Integrity  : {integrity_enh}%")
print("Raw Target Array Classification  :", "Good" if orig_pred == 1 else "Bad")
print("Restored Output Array Verdict    :", "Good" if enh_pred == 1 else "Bad")

feature_names = ["Mean", "SD", "Ent", "Lap", "Edg", "Skew", "Kurt", "Mich", "Bren", "RMS", "TECI"]
x_axis = np.arange(len(feature_names))

max_bounds = np.maximum(orig_features, enh_features) + 1e-5
norm_orig = (np.array(orig_features) / max_bounds) * 100
norm_enh = (np.array(enh_features) / max_bounds) * 100

plt.style.use('dark_background')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.patch.set_facecolor('#08090c')

# Left Panel Bar Subplot Map
ax1.set_facecolor('#12131a')
ax1.bar(x_axis - 0.2, norm_orig, width=0.4, label="Raw Input Array Tensor", color='#2d2f3d')
ax1.bar(x_axis + 0.2, norm_enh, width=0.4, label="Tri-Stage Restored Matrix", color='#ff5a2b')
ax1.set_xticks(x_axis)
ax1.set_xticklabels(feature_names)
ax1.tick_params(colors='#52566b', labelsize=8)
ax1.set_title("11D Extracted Tensor Normalization Bounds (%)", color='#ffffff', fontsize=10, fontweight='bold')
ax1.legend(facecolor='#12131a', edgecolor='#1e202b')
ax1.grid(axis='y', color='#1e202b', linestyle=':', alpha=0.4)

# Right Panel Density Profile Subplot Map
ax2.set_facecolor('#12131a')
ax2.hist(img.ravel(), bins=50, histtype='stepfilled', alpha=0.25, color='#696c80', label='Raw Density Feed', density=True)
ax2.hist(img_final.ravel(), bins=50, histtype='stepfilled', alpha=0.4, color='#e11d48', label='Optimized Density Feed', density=True)
ax2.tick_params(colors='#52566b', labelsize=8)
ax2.set_title("Continuous Vector Power Spectrum Profile", color='#ffffff', fontsize=10, fontweight='bold')
ax2.legend(facecolor='#12131a', edgecolor='#1e202b')
ax2.grid(color='#1e202b', linestyle=':', alpha=0.4)

for ax in [ax1, ax2]:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#1e202b')
    ax.spines['bottom'].set_color('#1e202b')

plt.tight_layout()
plt.show()

# Execution Channel Windows
fig2, (im_ax1, im_ax2) = plt.subplots(1, 2, figsize=(10, 5))
fig2.patch.set_facecolor('#08090c')

im_ax1.imshow(img, cmap="gray")
im_ax1.set_title("Raw Source Target Matrix Array", color='#ffffff', fontsize=9)
im_ax1.axis("off")

im_ax2.imshow(img_final, cmap="gray")
im_ax2.set_title("Tri-Stage Optimization Output Channel", color='#ff5a2b', fontsize=9)
im_ax2.axis("off")

plt.tight_layout()
plt.show()

cv2.imwrite("output.jpg", img_final)
print("✅ Output array committed successfully to disk as output.jpg")