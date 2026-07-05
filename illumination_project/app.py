from flask import Flask, render_template, request
import cv2
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from werkzeug.utils import secure_filename

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def extract_advanced_11d_features(image):
    img_float = image.astype(float)
    mean = np.mean(img_float)
    std = np.std(img_float) + 1e-5

    # Core Spatial Analytics
    hist = np.histogram(image, bins=256, range=(0, 256))[0]
    hist = hist / (hist.sum() + 1e-5)
    entropy = -np.sum(hist * np.log2(hist + 1e-5))
    sharpness = cv2.Laplacian(image, cv2.CV_64F).var()
    edges = cv2.Canny(image, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size

    # Statistical Moments
    skewness = np.mean(((img_float - mean) / std) ** 3)
    kurtosis = np.mean(((img_float - mean) / std) ** 4) - 3.0

    # Dynamic Range Boundary Vectors
    min_val, max_val, _, _ = cv2.minMaxLoc(image)
    michelson_contrast = (max_val - min_val) / (max_val + min_val + 1e-5)

    # Brenner Gradient Alignment
    diff = (img_float[:, 2:] - img_float[:, :-2]) ** 2
    brenner_score = np.mean(diff)

    # RMS Noise Matrix
    local_blur = cv2.GaussianBlur(image, (5, 5), 0).astype(float)
    grain_residual = img_float - local_blur
    rms_granularity = np.sqrt(np.mean(grain_residual ** 2))

    # 11D Token: Tenengrad Edge Crispness Index (TECI)
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad_score = np.mean(sobel_x**2 + sobel_y**2)

    return [mean, std, entropy, sharpness, edge_density, skewness, kurtosis, michelson_contrast, brenner_score, rms_granularity, tenengrad_score]


def compute_adaptive_integrity(image):
    height, width = image.shape
    total_pixels = width * height
    resolution_weight = min(100.0, (total_pixels / 300000.0) * 100.0)
    sharpness_val = cv2.Laplacian(image, cv2.CV_64F).var()
    sharpness_weight = min(100.0, (sharpness_val / 300.0) * 100.0)
    return round((resolution_weight * 0.35) + (sharpness_weight * 0.65), 1)


def tri_stage_premium_restoration(img):
    # Stage 1: Frequency Domain Processing (Gaussian Homomorphic Filter)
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

    # Stage 2: Spatial Domain Contrast Realignment (CLAHE Matrix)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_spatial = clahe.apply(img_homomorphic)

    # Stage 3: Edge-Preserving Neighborhood Denoising (Bilateral Array)
    return cv2.bilateralFilter(img_spatial, d=7, sigmaColor=35, sigmaSpace=35)


# ==========================================
# ML ENGINE SEEDING
# ==========================================
X = []
y = []
dataset_path = "dataset"

if os.path.exists(dataset_path):
    for label in ["bad", "good"]:
        folder = os.path.join(dataset_path, label)
        if not os.path.exists(folder):
            continue
        for file in os.listdir(folder):
            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path, 0)
            if img is None:
                continue
            X.append(extract_advanced_11d_features(img))
            y.append(0 if label == "bad" else 1)

model = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42)
accuracy = 0

if len(X) > 1 and len(set(y)) == 2:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
elif len(X) > 0:
    model.fit(X, y)


@app.route("/", methods=["GET", "POST"])
def index():
    result, improvement, original_img, enhanced_img, graph_img = None, None, None, None, None
    orig_features, enh_features, error = None, None, None
    integrity_orig, integrity_enh = 0, 0
    accuracy_value = round(accuracy * 100, 2)

    if request.method == "POST":
        try:
            if "image" not in request.files:
                raise ValueError("Active data buffer stream token missing from frame injection.")

            file = request.files["image"]
            if file.filename == "":
                raise ValueError("Null identifier signature received from client input terminal.")

            filename = secure_filename(file.filename)
            original_path = os.path.join(app.config["UPLOAD_FOLDER"], "original_" + filename)
            enhanced_path = os.path.join(app.config["UPLOAD_FOLDER"], "enhanced_" + filename)
            graph_path = os.path.join(app.config["UPLOAD_FOLDER"], "graph_" + filename + ".png")

            file.save(original_path)
            img = cv2.imread(original_path, 0)

            if img is None:
                raise TypeError("Matrix buffer allocation error. File context unreadable.")

            enhanced = tri_stage_premium_restoration(img)
            cv2.imwrite(enhanced_path, enhanced)

            orig_features = extract_advanced_11d_features(img)
            enh_features = extract_advanced_11d_features(enhanced)
            
            integrity_orig = compute_adaptive_integrity(img)
            integrity_enh = compute_adaptive_integrity(enhanced)

            # Luxury Premium Analytics Chart Plot Mapping
            feature_names = ["Mean", "SD", "Ent", "Lap", "Edg", "Skew", "Kurt", "Mich", "Bren", "RMS", "TECI"]
            x_axis = np.arange(len(feature_names))

            max_bounds = np.maximum(orig_features, enh_features) + 1e-5
            norm_orig = (np.array(orig_features) / max_bounds) * 100
            norm_enh = (np.array(enh_features) / max_bounds) * 100

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), facecolor='#08090c')
            
            # Left Panel Bar Subplot (Matches Volcanic Charcoal Aesthetic)
            ax1.set_facecolor('#12131a')
            ax1.bar(x_axis - 0.2, norm_orig, width=0.4, label="Raw Matrix Input", color='#2d2f3d')
            ax1.bar(x_axis + 0.2, norm_enh, width=0.4, label="Restoration Core", color='#ff5a2b')
            ax1.set_xticks(x_axis)
            ax1.set_xticklabels(feature_names)
            ax1.tick_params(colors='#52566b', labelsize=8)
            ax1.set_title("11D Extracted Tensor Normalization Bounds (%)", color='#ffffff', fontsize=9, fontweight='bold', pad=12)
            ax1.legend(facecolor='#12131a', edgecolor='#1e202b', labelcolor='#9095b0', fontsize=8)
            ax1.grid(axis='y', color='#1e202b', linestyle=':', alpha=0.4)

            # Right Panel Distribution Spectrum Subplot
            ax2.set_facecolor('#12131a')
            ax2.hist(img.ravel(), bins=50, histtype='stepfilled', alpha=0.25, color='#696c80', label='Raw Input Density', density=True)
            ax2.hist(enhanced.ravel(), bins=50, histtype='stepfilled', alpha=0.4, color='#e11d48', label='Restored Output Density', density=True)
            ax2.tick_params(colors='#52566b', labelsize=8)
            ax2.set_title("Continuous Signal Power Spectrum Profile", color='#ffffff', fontsize=9, fontweight='bold', pad=12)
            ax2.legend(facecolor='#12131a', edgecolor='#1e202b', labelcolor='#9095b0', fontsize=8)
            ax2.grid(color='#1e202b', linestyle=':', alpha=0.4)

            for ax in [ax1, ax2]:
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_color('#1e202b')
                ax.spines['bottom'].set_color('#1e202b')

            plt.tight_layout()
            plt.savefig(graph_path, facecolor=fig.get_facecolor(), edgecolor='none', dpi=140)
            plt.close()

            orig_pred = model.predict([orig_features])[0]
            enh_pred = model.predict([enh_features])[0]

            result = "Good" if enh_pred == 1 else "Bad"
            if enh_pred > orig_pred:
                improvement = "Signal Matrix Variance Optimized"
            elif enh_pred == orig_pred:
                improvement = "No Structural Shift Detected"
            else:
                improvement = "Signal Resolution Degraded"

            original_img, enhanced_img, graph_img = original_path, enhanced_path, graph_path

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html", result=result, improvement=improvement, original_img=original_img,
        enhanced_img=enhanced_img, graph_img=graph_img, orig_features=orig_features,
        enh_features=enh_features, error=error, accuracy=accuracy_value,
        integrity_orig=integrity_orig, integrity_enh=integrity_enh
    )


if __name__ == "__main__":
    app.run(debug=True)