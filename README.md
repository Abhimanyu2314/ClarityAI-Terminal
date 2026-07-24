<div align="center">

  <h1>💡 ClarityAI Terminal</h1>
  <p><strong>An Advanced Computer Vision Platform for Illumination Normalization using Homomorphic Filtering and AI Image Enhancement.</strong></p>

  <!-- Badges -->
  <a href="https://github.com/Abhimanyu2314/ClarityAI-Terminal/stargazers">
    <img src="https://img.shields.io/github/stars/Abhimanyu2314/ClarityAI-Terminal?style=for-the-badge&logo=github&color=gold" alt="Stars">
  </a>
  <a href="https://github.com/Abhimanyu2314/ClarityAI-Terminal/network/members">
    <img src="https://img.shields.io/github/forks/Abhimanyu2314/ClarityAI-Terminal?style=for-the-badge&logo=github&color=blue" alt="Forks">
  </a>
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python Version">
  </a>
  <a href="https://opencv.org/">
    <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  </a>
  <a href="https://github.com/Abhimanyu2314/ClarityAI-Terminal/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge" alt="License">
  </a>

  <br />
  <br />

  <a href="#-overview">Overview</a> •
  <a href="#-key-features">Key Features</a> •
  <a href="#-mathematical-foundation">Mathematical Foundation</a> •
  <a href="#-repository-structure">Repository Structure</a> •
  <a href="#-installation--setup">Installation & Setup</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-documentation">Documentation</a> •
  <a href="#-author">Author</a>

</div>

---

## 📌 Overview

**ClarityAI Terminal** is an enterprise-grade image processing suite engineered to eliminate uneven lighting, heavy shadows, and low-visibility conditions in digital images.

Using **Homomorphic Filtering in the Frequency Domain**, the platform separates low-frequency illumination variations from high-frequency scene details (reflectance). Coupled with an interactive web UI (`app.py`), users can upload degraded images and inspect normalized, contrast-enhanced outputs in real time.

---

## ✨ Key Features

- **☀️ Homomorphic Illumination Correction:** Frequency-domain transformation (FFT) to compress dynamic range and boost high-frequency contrast.
- **🖼️ Real-Time Web Terminal:** Web application interface (`app.py`) built with Flask for drag-and-drop image processing.
- **📊 Dataset Experimentation Notebooks:** Interactive Jupyter notebook (`Untitled.ipynb`) detailing filter parameter tuning and histogram equalization tests.
- **⚡ Fast Matrix Processing:** Optimized NumPy and OpenCV backend routines for low-latency batch image transformations.
- **📑 Comprehensive Technical Reports:** In-depth documentation included (`FIP REPORT.docx` and technical PDFs).

---

## 🧮 Mathematical Foundation

An image $f(x,y)$ can be modeled as the product of **illumination** $i(x,y)$ and **reflectance** $r(x,y)$:

$$f(x,y) = i(x,y) \cdot r(x,y)$$

### Homomorphic Filtering Workflow

1. **Logarithmic Transformation:** Convert multiplicative components into additive components:
   $$\ln(f(x,y)) = \ln(i(x,y)) + \ln(r(x,y))$$

2. **Fourier Transform:** Shift to the frequency domain:
   $$\mathcal{F}\{\ln(f(x,y))\} = \mathcal{F}\{\ln(i(x,y))\} + \mathcal{F}\{\ln(r(x,y))\}$$

3. **High-Pass Filtering:** Apply a transfer function $H(u,v)$ to attenuate low frequencies (illumination changes) and amplify high frequencies (object edges/details):
   $$S(u,v) = H(u,v) \cdot \mathcal{F}\{\ln(f(x,y))\}$$

4. **Inverse Fourier & Exponential:** Return to the spatial domain:
   $$g(x,y) = \exp\left(\mathcal{F}^{-1}\{S(u,v)\}\right)$$

---

## 📁 Repository Structure

```text
ClarityAI-Terminal/
│
├── illumination_project/
│   ├── dataset/                                                 # Training and evaluation image samples
│   ├── static/uploads/                                         # Processed & temporary file storage
│   ├── templates/                                               # Web application UI HTML pages
│   ├── FIP REPORT.docx                                          # Project report document
│   ├── Illumination-Normalization-Using-Homomorphic-Filtering...# Detailed research paper
│   ├── Untitled.ipynb                                          # Algorithm design & notebook experiments
│   ├── app.py                                                  # Flask Web Terminal application
│   ├── main.py                                                 # Core CLI & algorithm processing engine
│   ├── input.jpg / output.jpg / test.jpg                        # Sample benchmark images
│   └── README.md                                                # Submodule documentation
│
└── README.md                                                    # Main repository documentation
