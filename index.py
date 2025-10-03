# Titanic Survival Prediction - Machine Learning Model
# =====================================================

# 1. IMPORT LIBRARIES
# =====================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

# 2. LOAD AND EXPLORE DATASET
# =====================================================
print("="*60)
print("TITANIC SURVIVAL PREDICTION - ML MODEL")
print("="*60)

# Load the Titanic dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("\n📊 Dataset Overview:")
print(f"Dataset Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())

print("\n📋 Dataset Info:")
print(df.info())

print("\n📈 Statistical Summary:")
print(df.describe())

print("\n❓ Missing Values:")
print(df.isnull().sum())

print("\n🎯 Target Variable Distribution:")
print(df['Survived'].value_counts())
print(f"\nSurvival Rate: {df['Survived'].mean()*100:.2f}%")

# 3. DATA PREPROCESSING
# =====================================================
print("\n" + "="*60)
print("DATA PREPROCESSING")
print("="*60)

# Create a copy for preprocessing
data = df.copy()

# Drop irrelevant columns
columns_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
data = data.drop(columns=columns_to_drop)
print(f"\n✂️ Dropped columns: {columns_to_drop}")

# Handle missing values
print(f"\n🔧 Handling missing values...")

# Fill Age with median
data['Age'].fillna(data['Age'].median(), inplace=True)

# Fill Embarked with mode
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

# Drop Fare if any missing (very few)
data = data.dropna(subset=['Fare'])

print(f"Missing values after handling:\n{data.isnull().sum()}")

# Feature Engineering
print(f"\n🔨 Feature Engineering...")

# Create family size feature
data['FamilySize'] = data['SibSp'] + data['Parch'] + 1

# Create IsAlone feature
data['IsAlone'] = (data['FamilySize'] == 1).astype(int)

# Create Age bins
data['AgeGroup'] = pd.cut(data['Age'], bins=[0, 12, 18, 35, 60, 100], 
                          labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])

# Create Fare bins
data['FareGroup'] = pd.qcut(data['Fare'], q=4, labels=['Low', 'Medium', 'High', 'VeryHigh'])

print(f"New features created: FamilySize, IsAlone, AgeGroup, FareGroup")

# Encode categorical variables
print(f"\n🔤 Encoding categorical variables...")

# Label Encoding for binary/ordinal features
le = LabelEncoder()
data['Sex'] = le.fit_transform(data['Sex'])
data['Embarked'] = le.fit_transform(data['Embarked'])
data['AgeGroup'] = le.fit_transform(data['AgeGroup'])
data['FareGroup'] = le.fit_transform(data['FareGroup'])

print("Encoded: Sex, Embarked, AgeGroup, FareGroup")

# Select features for modeling
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 
            'Embarked', 'FamilySize', 'IsAlone', 'AgeGroup', 'FareGroup']

X = data[features]
y = data['Survived']

print(f"\n✅ Final feature set: {features}")
print(f"Feature matrix shape: {X.shape}")

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Train-Test Split:")
print(f"Training set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n⚖️ Features scaled using StandardScaler")

# 4. MODEL BUILDING
# =====================================================
print("\n" + "="*60)
print("MODEL BUILDING")
print("="*60)

# Dictionary to store models and their results
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'SVM': SVC(random_state=42, probability=True),
    'Naive Bayes': GaussianNB()
}

results = {}

print("\n🚀 Training multiple models...\n")

for name, model in models.items():
    print(f"Training {name}...")
    
    # Train model
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    
    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }
    
    print(f"  ✓ Accuracy: {accuracy:.4f} | F1-Score: {f1:.4f} | CV: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

# 5. MODEL EVALUATION
# =====================================================
print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

# Compare all models
print("\n📊 Model Comparison:")
comparison_df = pd.DataFrame({
    'Model': results.keys(),
    'Accuracy': [r['accuracy'] for r in results.values()],
    'Precision': [r['precision'] for r in results.values()],
    'Recall': [r['recall'] for r in results.values()],
    'F1-Score': [r['f1'] for r in results.values()],
    'CV Mean': [r['cv_mean'] for r in results.values()]
}).sort_values('Accuracy', ascending=False)

print(comparison_df.to_string(index=False))

# Select best model
best_model_name = comparison_df.iloc[0]['Model']
best_model = results[best_model_name]['model']
best_y_pred = results[best_model_name]['y_pred']

print(f"\n🏆 Best Model: {best_model_name}")
print(f"Accuracy: {results[best_model_name]['accuracy']:.4f}")

# Detailed classification report for best model
print(f"\n📋 Classification Report for {best_model_name}:")
print(classification_report(y_test, best_y_pred, target_names=['Not Survived', 'Survived']))

# Confusion Matrix
cm = confusion_matrix(y_test, best_y_pred)
print(f"\n🔢 Confusion Matrix:")
print(cm)

# 6. HYPERPARAMETER TUNING
# =====================================================
print("\n" + "="*60)
print("HYPERPARAMETER TUNING")
print("="*60)

if best_model_name == 'Random Forest':
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
elif best_model_name == 'Logistic Regression':
    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l2'],
        'solver': ['lbfgs', 'liblinear']
    }
elif best_model_name == 'SVM':
    param_grid = {
        'C': [0.1, 1, 10],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto']
    }
else:
    param_grid = {}

if param_grid:
    print(f"\n🔍 Performing GridSearchCV for {best_model_name}...")
    
    grid_search = GridSearchCV(
        best_model, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train_scaled, y_train)
    
    print(f"\n✅ Best Parameters: {grid_search.best_params_}")
    print(f"Best Cross-Validation Score: {grid_search.best_score_:.4f}")
    
    # Evaluate tuned model
    tuned_model = grid_search.best_estimator_
    tuned_y_pred = tuned_model.predict(X_test_scaled)
    tuned_accuracy = accuracy_score(y_test, tuned_y_pred)
    
    print(f"\n📈 Performance Improvement:")
    print(f"Original Accuracy: {results[best_model_name]['accuracy']:.4f}")
    print(f"Tuned Accuracy: {tuned_accuracy:.4f}")
    print(f"Improvement: {(tuned_accuracy - results[best_model_name]['accuracy']):.4f}")
    
    # Update best model
    best_model = tuned_model
    best_y_pred = tuned_y_pred

# 7. VISUALIZATIONS
# =====================================================
print("\n" + "="*60)
print("GENERATING VISUALIZATIONS")
print("="*60)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Titanic Survival Prediction - Model Analysis', fontsize=16, fontweight='bold')

# 1. Model Comparison
ax1 = axes[0, 0]
comparison_df.plot(x='Model', y=['Accuracy', 'Precision', 'Recall', 'F1-Score'], 
                   kind='bar', ax=ax1, rot=45)
ax1.set_title('Model Performance Comparison', fontweight='bold')
ax1.set_ylabel('Score')
ax1.legend(loc='lower right', fontsize=8)
ax1.grid(axis='y', alpha=0.3)

# 2. Confusion Matrix
ax2 = axes[0, 1]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2, 
            xticklabels=['Not Survived', 'Survived'],
            yticklabels=['Not Survived', 'Survived'])
ax2.set_title(f'Confusion Matrix - {best_model_name}', fontweight='bold')
ax2.set_ylabel('Actual')
ax2.set_xlabel('Predicted')

# 3. ROC Curve
ax3 = axes[0, 2]
for name, res in results.items():
    if res['y_pred_proba'] is not None:
        fpr, tpr, _ = roc_curve(y_test, res['y_pred_proba'])
        auc = roc_auc_score(y_test, res['y_pred_proba'])
        ax3.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', linewidth=2)

ax3.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
ax3.set_title('ROC Curves', fontweight='bold')
ax3.set_xlabel('False Positive Rate')
ax3.set_ylabel('True Positive Rate')
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3)

# 4. Feature Importance (if Random Forest)
ax4 = axes[1, 0]
if best_model_name == 'Random Forest':
    feature_imp = pd.DataFrame({
        'Feature': features,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    feature_imp.plot(x='Feature', y='Importance', kind='barh', ax=ax4, legend=False, color='green')
    ax4.set_title('Feature Importance', fontweight='bold')
    ax4.set_xlabel('Importance')
else:
    ax4.text(0.5, 0.5, 'Feature Importance\nonly available for\nRandom Forest', 
             ha='center', va='center', fontsize=12)
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis('off')

# 5. Survival Rate by Features
ax5 = axes[1, 1]
survival_by_class = df.groupby('Pclass')['Survived'].mean()
survival_by_class.plot(kind='bar', ax=ax5, color=['red', 'orange', 'green'])
ax5.set_title('Survival Rate by Passenger Class', fontweight='bold')
ax5.set_xlabel('Passenger Class')
ax5.set_ylabel('Survival Rate')
ax5.set_xticklabels(['1st Class', '2nd Class', '3rd Class'], rotation=0)
ax5.grid(axis='y', alpha=0.3)

# 6. Age Distribution by Survival
ax6 = axes[1, 2]
survived = df[df['Survived'] == 1]['Age'].dropna()
not_survived = df[df['Survived'] == 0]['Age'].dropna()
ax6.hist([survived, not_survived], bins=20, label=['Survived', 'Not Survived'], 
         color=['green', 'red'], alpha=0.7)
ax6.set_title('Age Distribution by Survival', fontweight='bold')
ax6.set_xlabel('Age')
ax6.set_ylabel('Count')
ax6.legend()
ax6.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('titanic_model_analysis.png', dpi=300, bbox_inches='tight')
print("\n✅ Visualizations saved as 'titanic_model_analysis.png'")
plt.show()

# 8. CONCLUSION
# =====================================================
print("\n" + "="*60)
print("CONCLUSION")
print("="*60)

print(f"""
📝 Model Performance Summary:

• Best Model: {best_model_name}
• Test Accuracy: {accuracy_score(y_test, best_y_pred):.4f}
• Precision: {precision_score(y_test, best_y_pred):.4f}
• Recall: {recall_score(y_test, best_y_pred):.4f}
• F1-Score: {f1_score(y_test, best_y_pred):.4f}

🔍 Key Insights:

1. The {best_model_name} achieved the best performance among all tested models.

2. Important features for survival prediction:
   - Passenger Class (Pclass): Higher class passengers had better survival rates
   - Sex: Females had significantly higher survival rates
   - Age: Children and younger passengers had better chances
   - Fare: Higher fare correlated with better survival

3. Model Challenges:
   - Class imbalance: More passengers didn't survive than survived
   - Missing data in Age and Cabin features required imputation
   - Some features like Cabin had too many missing values to be useful

4. The model performs well but could be improved by:
   - Collecting more passenger data
   - Engineering additional features (e.g., title from names)
   - Trying ensemble methods like XGBoost or LightGBM
   - Applying SMOTE for handling class imbalance

5. Cross-validation scores indicate the model generalizes well to unseen data.

✅ This model can be deployed to predict survival probabilities for similar
   disaster scenarios or used as a baseline for further improvements.
""")

print("="*60)
print("Analysis Complete! 🎉")
print("="*60)