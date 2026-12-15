# Heart_Stroke_Risk_Predictor
![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)

An interactive machine learning web application built with Streamlit and Scikit-learn that estimates cardiovascular disease risk based on standard clinical parameters, patient vitals, and ECG readings.

## 🚀 Key Features

* Instant ML Risk Assessment: Predicts High Risk or Low Risk of heart disease along with an estimated risk probability score and visual progress meter.
* Structured Clinical Interface: Clean, theme-adaptive two-column input form separating Patient Profile & Vitals from Cardiac & Exercise Metrics.
* Built-in Clinical Glossary:Expandable sidebar guide explaining medical abbreviations (`TA`, `ATA`, `NAP`, `ASY`, `ST`, `LVH`, `Oldpeak`, `ST Slope`).
* Fast & Cached Inference:Uses `@st.cache_resource` to load serialized model artifacts once per session for responsive predictions.

## 📊 Dataset & Preprocessing

The model is trained on the `heart.csv` dataset (918 patient records, 12 attributes).

* Data Cleaning: Verified zero missing values and zero duplicates. Imputed physiologically invalid zero values in `Cholesterol` (172 records) using the non-zero mean (`244.64 mg/dL`).
* Feature Engineering: One-hot encoded categorical variables (`Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`) using `pd.get_dummies(..., drop_first=True)`, producing 15 predictive features.
* Scaling & Split: Applied an 80/20 stratified train-test split (`random_state=42`) and standardized features with `StandardScaler`.

---

## 📈 Model Evaluation

Five classification algorithms were benchmarked on the held-out test set. K-Nearest Neighbors (KNN) achieved the highest Accuracy and F1 Score and was selected for deployment.

| Model | Test Accuracy | F1 Score | Status |
| :--- | :---: | :---: | :--- |
| K-Nearest Neighbors (KNN) | 88.59% | 0.8986 | ✅ Selected & Deployed |
| Logistic Regression | 88.04% | 0.8932 | Evaluated |
| Naive Bayes (`GaussianNB`) | 86.96% | 0.8788 | Evaluated |
| SVM (RBF Kernel) | 86.41% | 0.8804 | Evaluated |
| Decision Tree | 75.54% | 0.7668 | Evaluated |

---

## 📁 Project Structure

```text
├── app.py                      # Main Streamlit web application
├── HeartDeseaseProject.ipynb   # EDA, preprocessing, and model training notebook
├── KNN_heart.pkl               # Serialized KNN classification model
├── scaler.pkl                  # Fitted StandardScaler object
├── columns.pkl                 # Expected feature column schema
├── requirements.txt            # Python dependencies for deployment
├── heart.csv                   # Clinical dataset (918 records)
└── README.md                   # Project documentation
```

---

## 🛠️ Tech Stack

* **Frontend / Deployment:** Streamlit
* **Machine Learning:** Scikit-learn, Joblib
* **Data Manipulation:** Pandas, NumPy
* **Exploratory Data Analysis:** Matplotlib, Seaborn

---

## 💻 Running Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Deployment (Streamlit Community Cloud)

1. Push `app.py`, `requirements.txt`, `KNN_heart.pkl`, `scaler.pkl`, and `columns.pkl` to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click New app.
3. Select your repository, branch, and set `app.py` as the main file path.
4. Click Deploy.

---

## ⚠️ Medical Disclaimer

This application is for educational and preliminary screening purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified cardiologist or healthcare provider for medical concerns.

---

## 👨‍💻 Author

Developed by: Rahul Maske
