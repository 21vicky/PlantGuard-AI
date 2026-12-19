<div align="center">

<img src="assets/banner.svg" alt="PlantGuard AI" width="100%"/>

<a href="https://github.com/21vicky/PlantGuard-AI">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3000&pause=1000&color=4ADE80&center=true&vCenter=true&width=760&height=45&lines=Upload+a+leaf+image;Get+the+top+3+predicted+plant+conditions;See+confidence+scores+and+care+guidance;Powered+by+MobileNetV2+transfer+learning" alt="Typing animation" />
</a>

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
</p>

<p>
  <a href="#-about">About</a> •
  <a href="#-screenshots">Screenshots</a> •
  <a href="#-how-it-works">How it works</a> •
  <a href="#-dataset">Dataset</a> •
  <a href="#-model-evaluation">Evaluation</a> •
  <a href="#-getting-started">Get started</a> •
  <a href="#%EF%B8%8F-disclaimer">Disclaimer</a>
</p>

</div>

---

## 🌿 About

**PlantGuard AI** is a deep-learning-powered web application that analyzes plant leaf images and predicts possible plant diseases using **MobileNetV2** and **TensorFlow**.

Upload a leaf image, receive the model's top 3 predictions, view confidence scores, and explore plant health information through an interactive Streamlit interface.

### ✨ Features

| | Feature |
|---|---|
| 🌱 | AI-powered plant disease classification |
| 🧠 | MobileNetV2 transfer learning |
| 📷 | Leaf image upload and preview |
| 🔍 | Top 3 predicted plant conditions |
| 📊 | Prediction confidence scores |
| 🌿 | Plant disease information and care guidance |
| ⚡ | Interactive Streamlit web interface |
| 📱 | Responsive, user-friendly UI |

<div align="center">

| 🎯 Validation Accuracy | 📉 Validation Loss | 🏷️ Classes | 🖼️ Images |
|:---:|:---:|:---:|:---:|
| **95.53%** | **0.1308** | **38** | **54,305** |

</div>

---

## 📸 Screenshots

<table>
  <tr>
    <td align="center"><b>🏠 Home Page</b><br/><img src="screenshots/home.png" alt="PlantGuard AI Home"/></td>
    <td align="center"><b>🔍 Disease Prediction</b><br/><img src="screenshots/prediction.png" alt="PlantGuard AI Prediction"/></td>
  </tr>
</table>

<div align="center">
  <b>📖 Plant Disease Information</b><br/>
  <img src="screenshots/disease-info.png" alt="Disease Information" width="75%"/>
</div>

---

## 🔄 How It Works

<div align="center">
  <img src="assets/flow.svg" alt="PlantGuard AI pipeline" width="100%"/>
</div>

<details>
<summary><b>🔍 Show the detailed project workflow</b></summary>

```mermaid
flowchart TD
    A["Upload Leaf Image"] --> B["Image Preprocessing"]
    B --> C["Resize to 160 × 160"]
    C --> D["MobileNetV2 Model"]
    D --> E["Feature Extraction"]
    E --> F["Disease Classification"]
    F --> G["Top 3 Predictions"]
    G --> H["Confidence Scores"]
    H --> I["Plant Health Information"]
    I --> J["Display Results in Streamlit"]
```

</details>

## 🧠 Model Architecture

PlantGuard AI uses MobileNetV2 with transfer learning and a custom classification head.

<details>
<summary><b>🔍 Show the architecture diagram</b></summary>

```mermaid
flowchart TD
    A["Input Image 160 × 160 × 3"] --> B["MobileNetV2"]
    B --> C["Pretrained Feature Extraction"]
    C --> D["Global Average Pooling"]
    D --> E["Dropout 0.2"]
    E --> F["Dense Layer - 38 Classes"]
    F --> G["Softmax Activation"]
    G --> H["Predicted Class Probabilities"]
```

</details>

| Setting | Value |
|---|---|
| Architecture | MobileNetV2 |
| Transfer learning | ImageNet pretrained weights |
| Input dimensions | 160 × 160 × 3 |
| Output classes | 38 |
| Optimizer | Adam |
| Loss function | Sparse Categorical Crossentropy |
| Batch size | 16 |
| Training epochs | Up to 5 |

---

## 📊 Dataset

The project uses the **PlantVillage** color image dataset, loaded with TensorFlow's `image_dataset_from_directory`.

| Detail | Value |
|---|---:|
| Total color images | 54,305 |
| Number of classes | 38 |
| Training images | 43,444 |
| Validation images | 10,861 |
| Split | 80% Training / 20% Validation |

> **Note:** The dataset is not included in this repository. Download and organize it locally before training.

<details>
<summary><b>📁 Expected dataset structure</b></summary>

```text
dataset/
└── plantvillage dataset/
    └── color/
        ├── Apple___Apple_scab/
        ├── Apple___Black_rot/
        ├── Apple___healthy/
        └── ... 38 class folders
```

</details>

## 📈 Model Evaluation

| Metric | Result |
|---|---:|
| Validation Accuracy | **95.53%** |
| Validation Loss | **0.1308** |

The model was evaluated on the validation split used during training.

> ⚠️ **Important:** Validation accuracy does not guarantee the same performance on real-world leaf photographs. Prediction confidence is not a measure of guaranteed diagnostic accuracy.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| 🐍 Python | Core programming |
| 🤖 TensorFlow / Keras | Deep learning |
| 🧠 MobileNetV2 | Image classification |
| 🔢 NumPy | Image processing |
| 🖼️ Pillow | Image loading and resizing |
| 🖥️ Streamlit | Web application |
| 📉 Matplotlib | Data visualization |
| 📏 Scikit-learn | Model evaluation |

## 📂 Project Structure

<details>
<summary><b>Click to expand</b></summary>

```text
PlantGuard-AI/
│
├── assets/                 # README banner and pipeline animation
├── models/
│   ├── plantguard_best.keras
│   └── class_names.json
│
├── screenshots/
│   ├── home.png
│   ├── prediction.png
│   └── disease-info.png
│
├── test_images/
├── utils/
│
├── app.py
├── train.py
├── predict.py
├── evaluate.py
├── requirements.txt
├── .gitignore
└── README.md
```

</details>

---

## 🚀 Getting Started

```bash
# 1. Clone
git clone https://github.com/21vicky/PlantGuard-AI.git
cd PlantGuard-AI

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The application will open in your browser.

> **Note:** The trained model (`plantguard_best.keras`) and class names file (`class_names.json`) must be present inside the `models/` directory to run the application.

### 🔬 Train, evaluate and predict

After downloading and organizing the PlantVillage dataset:

```bash
python train.py       # trains the MobileNetV2 classifier and saves the model + class names to models/
python evaluate.py    # evaluates the trained model
python predict.py     # asks for a leaf image path and predicts
```

---

## ⚠️ Disclaimer

PlantGuard AI is an educational AI project. Its predictions are intended for informational purposes and should not replace professional agricultural diagnosis. Model predictions may be incorrect, especially with poor-quality images or photographs outside the training dataset.

## 👨‍💻 Developer

<table>
  <tr>
    <td>
      <b>Vignesh U</b><br/>
      Full Stack Developer | Python | AI & Machine Learning<br/><br/>
      <a href="https://github.com/21vicky"><img src="https://img.shields.io/badge/GitHub-21vicky-181717?style=flat-square&logo=github"/></a>
      <a href="https://linkedin.com/in/vignesh1121"><img src="https://img.shields.io/badge/LinkedIn-vignesh1121-0A66C2?style=flat-square&logo=linkedin&logoColor=white"/></a>
    </td>
  </tr>
</table>

<div align="center">

⭐ **If you find this project interesting, consider giving the repository a star!** ⭐

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:4ade80,100:bef264&height=100&section=footer" width="100%" alt=""/>

</div>
