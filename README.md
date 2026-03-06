# Diabetes Prediction System

## Overview
This project implements a machine learning-based diabetes prediction system using Support Vector Machine (SVM) classification. The model analyzes patient health metrics to predict whether a person is diabetic or non-diabetic.

## Dataset
- **File**: `diabetes.csv`
- **Features**: 8 input features
  - **Pregnancies**: Number of times pregnant
  - **Glucose**: Plasma glucose concentration
  - **BloodPressure**: Diastolic blood pressure (mmHg)
  - **SkinThickness**: Triceps skin fold thickness (mm)
  - **Insulin**: 2-Hour serum insulin (mu U/ml)
  - **BMI**: Body Mass Index (weight in kg/(height in m)²)
  - **DiabetesPedigreeFunction**: Diabetes pedigree function score
  - **Age**: Age in years
- **Target**: Outcome (0 = Non-diabetic, 1 = Diabetic)

## Project Structure
```
Diabetes prediction/
├── README.md                    # Project documentation
├── Diabities_predition.ipynb    # Main Jupyter notebook
└── diabetes.csv                 # Dataset
```

## Workflow

### 1. Data Collection and Analysis
- Load the diabetes dataset from CSV file
- Explore dataset structure (shape, statistical measures)
- Analyze class distribution and feature means by outcome

### 2. Data Preprocessing
- **Data Standardization**: Use `StandardScaler` to normalize features to have mean=0 and standard deviation=1
- **Train-Test Split**: Split data into 80% training and 20% test sets with stratification

### 3. Model Training
- **Algorithm**: Support Vector Machine (SVM) with linear kernel
- **Objective**: Learn the boundary between diabetic and non-diabetic patients

### 4. Model Evaluation
- Calculate accuracy on training data
- Calculate accuracy on test data
- Ensure model generalizes well without overfitting

### 5. Prediction
- Preprocess new input data (standardize)
- Use trained model to predict whether a patient is diabetic

## Key Libraries
```
- numpy: Numerical computations
- pandas: Data manipulation and analysis
- scikit-learn: Machine learning
  - StandardScaler: Feature normalization
  - train_test_split: Data splitting
  - svm.SVC: Support Vector Machine classifier
  - accuracy_score: Model evaluation metric
```

## Requirements
Install required libraries:
```bash
pip install numpy pandas scikit-learn
```

## Usage

### Running the Notebook
1. Open `Diabities_predition.ipynb` in Jupyter Notebook or JupyterLab
2. Ensure `diabetes.csv` is in the same directory
3. Run all cells sequentially to:
   - Load and explore the dataset
   - Preprocess and standardize the data
   - Train the SVM model
   - Evaluate model performance
   - Make predictions on sample data

### Making Predictions
To predict diabetes for a specific patient, modify the `input_data` tuple with their health metrics:
```python
input_data = (pregnancies, glucose, blood_pressure, skin_thickness, 
              insulin, bmi, diabetes_pedigree_function, age)
```

## Model Performance
- The model includes accuracy metrics for both training and test datasets
- Performance is evaluated using accuracy score to ensure the model generalizes well

## Notes
- Always standardize input data before making predictions (crucial for SVM performance)
- The model is trained on specific dataset characteristics; real-world deployment requires medical validation
- This is a demonstration project for educational purposes

## Future Improvements
- Tune hyperparameters (kernel type, C value)
- Implement cross-validation
- Compare with other algorithms (Random Forest, Logistic Regression)
- Add feature importance analysis
- Implement confusion matrix and ROC-AUC metrics

## Author
Educational Project

## License
Open for educational and research purposes
