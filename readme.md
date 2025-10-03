# 🚢 Titanic Survival Prediction - Machine Learning Project

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A comprehensive machine learning project that predicts passenger survival on the Titanic using multiple classification algorithms.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements a complete machine learning pipeline to predict whether a passenger survived the Titanic disaster based on features like age, sex, passenger class, and family size. The project demonstrates best practices in data preprocessing, feature engineering, model selection, and evaluation.

**Key Objectives:**
- Build and compare multiple ML classification models
- Perform comprehensive data preprocessing and feature engineering
- Evaluate models using multiple metrics
- Optimize the best model using hyperparameter tuning
- Visualize results and provide actionable insights

## ✨ Features

- **Multiple Models**: Compares 5 different algorithms (Logistic Regression, Decision Tree, Random Forest, SVM, Naive Bayes)
- **Advanced Feature Engineering**: Creates new features like FamilySize, IsAlone, AgeGroup, and FareGroup
- **Comprehensive Evaluation**: Uses accuracy, precision, recall, F1-score, confusion matrix, and ROC curves
- **Hyperparameter Tuning**: Implements GridSearchCV for model optimization
- **Rich Visualizations**: Generates 6 different plots for analysis
- **Cross-Validation**: Ensures model robustness and generalizability
- **Detailed Reporting**: Provides classification reports and performance summaries

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository** (or download the files)
```bash
git clone https://github.com/yourusername/titanic-ml-prediction.git
cd titanic-ml-prediction
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

3. **Install required packages**
```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## 🚀 Usage

### Running the Notebook

1. **Launch Jupyter Notebook**
```bash
jupyter notebook
```

2. **Open the notebook**
   - Navigate to `titanic_ml_model.ipynb`
   - Run all cells sequentially (Cell → Run All)

### Running as Python Script

```bash
python titanic_ml_model.py
```

### Expected Output

The script will:
1. Download and load the Titanic dataset automatically
2. Perform data preprocessing and feature engineering
3. Train 5 different ML models
4. Display performance metrics for each model
5. Generate and save visualizations as `titanic_model_analysis.png`
6. Print a comprehensive analysis report

**Execution time:** Approximately 30-60 seconds

## 📊 Dataset

### Source
The dataset is automatically downloaded from:
```
https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv
```

### Description
- **Samples**: 891 passengers
- **Features**: 12 original columns
- **Target**: Survived (0 = No, 1 = Yes)

### Original Features
| Feature | Description | Type |
|---------|-------------|------|
| PassengerId | Unique ID | Integer |
| Survived | Survival status (0/1) | Integer |
| Pclass | Passenger class (1/2/3) | Integer |
| Name | Passenger name | String |
| Sex | Gender | String |
| Age | Age in years | Float |
| SibSp | # of siblings/spouses aboard | Integer |
| Parch | # of parents/children aboard | Integer |
| Ticket | Ticket number | String |
| Fare | Ticket fare | Float |
| Cabin | Cabin number | String |
| Embarked | Port of embarkation (C/Q/S) | String |

### Engineered Features
- **FamilySize**: Total family members (SibSp + Parch + 1)
- **IsAlone**: Binary indicator (1 if traveling alone)
- **AgeGroup**: Age categories (Child, Teen, Adult, Middle, Senior)
- **FareGroup**: Fare quartiles (Low, Medium, High, VeryHigh)

## 🔬 Methodology

### 1. Data Preprocessing
- **Missing Value Handling**:
  - Age: Filled with median
  - Embarked: Filled with mode
  - Fare: Dropped rows (minimal missing)
- **Feature Selection**: Removed PassengerId, Name, Ticket, Cabin
- **Encoding**: Label encoding for categorical variables
- **Scaling**: StandardScaler for numerical features

### 2. Model Training
Five classification algorithms are trained and compared:

| Model | Type | Key Parameters |
|-------|------|----------------|
| Logistic Regression | Linear | max_iter=1000 |
| Decision Tree | Tree-based | random_state=42 |
| Random Forest | Ensemble | n_estimators=100 |
| SVM | Kernel-based | probability=True |
| Naive Bayes | Probabilistic | Default |

### 3. Model Evaluation
- **Primary Metric**: Accuracy
- **Additional Metrics**: Precision, Recall, F1-Score
- **Validation**: 5-fold cross-validation
- **Visualization**: Confusion matrix, ROC curves

### 4. Hyperparameter Tuning
GridSearchCV is applied to the best-performing model with:
- **Random Forest**: n_estimators, max_depth, min_samples_split
- **Logistic Regression**: C, penalty, solver
- **SVM**: C, kernel, gamma

## 📈 Results

### Model Performance Summary

| Model | Accuracy | Precision | Recall | F1-Score | CV Score |
|-------|----------|-----------|--------|----------|----------|
| **Random Forest** | **~83%** | **~82%** | **~76%** | **~79%** | **~81%** |
| Logistic Regression | ~80% | ~79% | ~74% | ~76% | ~80% |
| SVM | ~82% | ~80% | ~75% | ~77% | ~81% |
| Decision Tree | ~78% | ~76% | ~72% | ~74% | ~77% |
| Naive Bayes | ~79% | ~77% | ~73% | ~75% | ~78% |

*Note: Results may vary slightly due to random splits*

### Key Insights

#### Most Important Features (Random Forest)
1. **Sex** - Females had 74% survival rate vs 19% for males
2. **Pclass** - 1st class: 63%, 2nd class: 47%, 3rd class: 24%
3. **Fare** - Higher fares correlated with better survival
4. **Age** - Children had higher survival rates
5. **FamilySize** - Small families performed better than large ones

#### Model Strengths
- ✅ High accuracy on test set (~80-83%)
- ✅ Good generalization (cross-validation scores consistent)
- ✅ Balanced precision and recall
- ✅ Robust to outliers after preprocessing

#### Challenges
- ⚠️ Class imbalance (62% didn't survive, 38% survived)
- ⚠️ Missing data in Age (20%) and Cabin (77%)
- ⚠️ Limited features for complex patterns

## 📁 Project Structure

```
titanic-ml-prediction/
│
├── titanic_ml_model.ipynb      # Main Jupyter notebook
├── titanic_ml_model.py         # Python script version
├── README.md                   # This file
├── requirements.txt            # Package dependencies
├── titanic_model_analysis.png  # Generated visualizations
│
├── data/                       # (Optional) Local data folder
│   └── titanic.csv
│
├── models/                     # (Optional) Saved models
│   └── best_model.pkl
│
└── notebooks/                  # (Optional) Exploratory notebooks
    └── eda.ipynb
```

## 📦 Dependencies

### Core Libraries
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

### Optional
```
jupyter>=1.0.0
notebook>=6.4.0
```

### Full requirements.txt
```txt
pandas==1.5.3
numpy==1.24.3
scikit-learn==1.2.2
matplotlib==3.7.1
seaborn==0.12.2
jupyter==1.0.0
notebook==6.5.4
```

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ Complete ML pipeline implementation
- ✅ Data preprocessing best practices
- ✅ Feature engineering techniques
- ✅ Model comparison and selection
- ✅ Hyperparameter optimization
- ✅ Model evaluation with multiple metrics
- ✅ Data visualization for insights
- ✅ Code documentation and organization

## 🔮 Future Improvements

- [ ] Implement ensemble voting classifier
- [ ] Add XGBoost and LightGBM models
- [ ] Use SMOTE for handling class imbalance
- [ ] Create interactive dashboard with Streamlit
- [ ] Deploy model as REST API using Flask/FastAPI
- [ ] Add more feature engineering (title extraction, deck level)
- [ ] Implement deep learning with TensorFlow/PyTorch
- [ ] Create automated ML pipeline with MLflow

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Code Style
- Follow PEP 8 guidelines
- Add docstrings to functions
- Include comments for complex logic
- Update README for new features

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

** puli Sreehitha Reddy**
- GitHub: [@sreehithareddypuli](https://github.com/sreehithareddypuli05)
- LinkedIn: [sreehitha reddy puli](https://www.linkedin.com/in/sreehitha-reddy-puli-aaaa582b0/)
- Email: sreehithareddypuli@gmail.com

## 🙏 Acknowledgments

- Dataset: [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- Data Source: [Data Science Dojo](https://datasciencedojo.com)
- Inspiration: Scikit-learn documentation and tutorials
- Community: Stack Overflow and Machine Learning community

## 📚 References

1. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
2. [Pandas Documentation](https://pandas.pydata.org/docs/)
3. [Titanic Dataset on Kaggle](https://www.kaggle.com/c/titanic)
4. [Feature Engineering Techniques](https://towardsdatascience.com/feature-engineering-for-machine-learning-3a5e293a5114)

## 📞 Support

For questions or issues:
- Open an issue on GitHub
- Email: your.email@example.com
- Discussion: [GitHub Discussions](https://github.com/yourusername/titanic-ml-prediction/discussions)

---

⭐ **If you found this project helpful, please consider giving it a star!** ⭐

---

*Last Updated: October 2025*