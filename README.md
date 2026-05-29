# 🔬 Explainable AI (XAI) Dashboard

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME%20%7C%20PDP-00FFD4?style=flat)](https://github.com/kinjal-jayswal)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)

> **Built by [JK Data Lab](https://www.jkdatalab.com) | AI & Data Science Consulting**

A comprehensive **Explainable AI (XAI) dashboard** that makes black-box ML models transparent and interpretable. Features SHAP values, LIME-style explanations, Partial Dependence Plots, and Decision Boundary visualization.

---

## 🎯 Features

| Tab | Explanation Method | Purpose |
|-----|-------------------|---------|
| 📊 Feature Importance | Global Importance + Treemap | Which features matter most overall? |
| 🔬 SHAP Analysis | SHAP Values + Beeswarm + Waterfall | How does each feature push predictions? |
| 🎯 Single Prediction | LIME-style local explanation | Why was THIS prediction made? |
| 📈 Partial Dependence | PDP Plots | How does one feature affect predictions? |
| 🌐 Decision Boundary | 2D visualization | How does the model separate classes? |

---

## 🏗️ XAI Methods Explained

### SHAP (SHapley Additive exPlanations)
- Assigns each feature a contribution value for a specific prediction
- Positive SHAP = pushes prediction higher
- Negative SHAP = pushes prediction lower
- Sum of all SHAP values = final prediction

### Partial Dependence Plots (PDP)
- Shows marginal effect of one feature on predictions
- Holds all other features constant
- Reveals linear vs non-linear relationships

### Decision Boundary
- Visualizes how the model divides the feature space
- Shows confidence regions (probability heatmap)
- Helps understand model complexity

---

## 🚀 Quick Start

```bash
git clone https://github.com/kinjal-jayswal/xai-explainability-dashboard.git
cd xai-explainability-dashboard
pip install -r requirements.txt
streamlit run app.py
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Frontend** | Streamlit |
| **ML Models** | Scikit-learn (RF, GBM, LR) |
| **Visualization** | Plotly |
| **Datasets** | Breast Cancer, Iris, Diabetes |

---

## 📁 Project Structure

```
xai-explainability-dashboard/
├── app.py              # Main Streamlit application
├── requirements.txt    # Dependencies
├── .gitignore
└── README.md
```

---

## 💼 Why XAI Matters

- 🏦 **Finance** — Explain loan approval/rejection decisions
- 🏥 **Healthcare** — Justify medical diagnosis predictions
- ⚖️ **Legal/Compliance** — Meet GDPR explainability requirements
- 🎯 **Business** — Build trust in AI-powered decisions
- 🔍 **Debugging** — Detect model bias and errors

---

## 🤝 Custom XAI Solutions

Need explainability for your AI models? JK Data Lab builds:
- SHAP/LIME integration for existing models
- Custom explainability dashboards
- Regulatory compliance reports
- Model bias detection and fairness analysis

**📧 Contact: kinjal@jkdatalab.com**
**🌐 Website: [www.jkdatalab.com](https://www.jkdatalab.com)**

---

## 📄 License

MIT License — free to use for learning and inspiration.

---

<div align="center">
Built with ❤️ by <a href="https://www.jkdatalab.com">JK Data Lab</a><br>
AI & Data Science Consulting | Ahmedabad, India
</div>
