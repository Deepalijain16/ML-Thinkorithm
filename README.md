# 🚀 Data & ML Copilot

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![CustomTkinter](https://img.shields.io/badge/UI-CustomTkinter-blueviolet)
![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-orange)
![AI](https://img.shields.io/badge/AI-Groq%20%7C%20Llama%203-green)

A highly responsive, desktop-based automated Machine Learning (AutoML) application and AI Copilot. Built with `customtkinter`, this application allows data scientists and developers to load datasets, clean them, perform exploratory data analysis (EDA), get AI-powered pipeline suggestions, and automatically train ensemble ML models—all within a sleek, modern, tabbed interface.

---

## ✨ Features

* **🧠 AI Data Scientist Copilot:** Powered by Groq's high-speed inference and Meta's Llama 3 model, providing highly structured, expert-level pipeline suggestions based on your raw dataset schema.
* **🧹 Automated Data Cleaning:** Instantly handles missing values (median/mode imputation) and performs One-Hot Encoding on categorical text data for maximum algorithmic accuracy.
* **📊 Advanced Visualizations:** * Spearman Correlation Heatmaps (captures non-linear relationships).
  * Frequency distributions (combining KDE curves, histograms, and raw data strip plots).
* **🤖 Auto-ML Meta-Ensemble Training:** Automatically scales data, mitigates class imbalance, and trains a Soft-Voting Ensemble combining `RandomForest` and `HistGradientBoosting`. 
* **📈 Real-Time Dashboards:** Generates accuracy leaderboards, R² / Accuracy comparisons, and true Feature Importance charts natively in the app.
* **🌗 Modern UI:** Tabbed navigation (Overview, Copilot, Visualizations, Logs), asynchronous loading animations, and dynamic Dark/Light mode toggling.

---

## 🛠️ Installation

**1. Download the Code**
Download or clone this repository to your local machine.

**2. Install Dependencies**
Ensure you have Python 3.8+ installed. Open your terminal or command prompt and run the following command to install the required libraries:
```bash
pip install pandas matplotlib seaborn scikit-learn customtkinter openai