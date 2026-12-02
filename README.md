# Skin Disorder Prediction Using Machine Learning

**Python** | **Machine Learning** | **Scikit-learn** | **Multiclass Classification**

## Project Overview

Skin Disorder Prediction Using Machine Learning is a multiclass classification project that uses clinical and histopathological attributes to predict six categories of skin disorders.

Skin disorders belonging to the erythemato-squamous disease group share several clinical and histopathological characteristics, making their classification challenging.

This project explores different machine learning algorithms, compares their classification performance, and identifies the most suitable model using evaluation metrics and cross-validation.

The primary objective is to demonstrate how machine learning can support preliminary skin disorder classification research and provide insights into relevant clinical and histopathological features.

## Project Details

| Detail | Description |
|---|---|
| Project ID | PRCP-1027 |
| Project Name | Skin Disorder Prediction |
| Domain | Healthcare – Machine Learning |
| Problem Type | Multiclass Classification |
| Dataset Size | 366 records |
| Input Features | 34 |
| Target Classes | 6 |
| Selected Model | Support Vector Machine (SVM) |
| Kernel | RBF |

## Objectives

- Analyze clinical and histopathological skin disorder data.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Identify patterns and relationships among patient attributes.
- Implement and compare multiple classification algorithms.
- Optimize the best-performing model using GridSearchCV.
- Evaluate model performance using multiple classification metrics and cross-validation.
- Identify influential features using permutation importance.
- Provide suggestions to support early identification of skin disorders.

## Dataset Description

The dataset contains **366 patient records and 35 columns**, consisting of:

- 34 input attributes.
- 1 target attribute (`class`).

The input attributes include demographic, clinical and histopathological observations.

The Age attribute initially contained eight missing values represented by the `?` symbol. These were identified and handled during preprocessing.

### Target Classes

| Class | Skin Disorder |
|---|---|
| 1 | Psoriasis |
| 2 | Seborrheic Dermatitis |
| 3 | Lichen Planus |
| 4 | Pityriasis Rosea |
| 5 | Chronic Dermatitis |
| 6 | Pityriasis Rubra Pilaris |

### Class Distribution

| Class | Patient Records | Percentage |
|---|---:|---:|
| Psoriasis | 112 | 30.60% |
| Seborrheic Dermatitis | 61 | 16.67% |
| Lichen Planus | 72 | 19.67% |
| Pityriasis Rosea | 49 | 13.39% |
| Chronic Dermatitis | 52 | 14.21% |
| Pityriasis Rubra Pilaris | 20 | 5.46% |

The dataset exhibits class imbalance, with Psoriasis having the highest number of records and Pityriasis Rubra Pilaris having the lowest.

## Technologies Used

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Project Workflow

### 1. Data Collection and Inspection

- Load the dermatology dataset.
- Inspect dataset dimensions and data types.
- Identify missing values and duplicate records.
- Validate feature values and target classes.
- Examine descriptive statistics.

### 2. Data Preprocessing

- Replace hidden missing-value indicators (`?`) with NaN.
- Convert the Age attribute into numerical format.
- Apply median imputation.
- Separate input features and target variable.
- Split the dataset using an 80:20 stratified train-test split.
- Apply StandardScaler to scale-sensitive algorithms.
- Preserve imputed but unscaled data for algorithms that do not require feature scaling.

### 3. Exploratory Data Analysis (EDA)

The following analyses were performed:

- Patient age distribution.
- Skin disorder class distribution.
- Clinical and histopathological feature distributions.
- Age distribution across disease classes.
- Correlation heatmap.
- Outlier analysis using the IQR method.
- Feature value-range validation.
- Constant-feature analysis.
- Target class validation.

### 4. Machine Learning Algorithms

Seven classification algorithms were implemented and evaluated:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Decision Tree
5. Random Forest
6. Gradient Boosting
7. Gaussian Naive Bayes

### 5. Model Evaluation

The models were evaluated using the following metrics:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- Classification Report
- Confusion Matrix

Five-fold Stratified Cross-Validation was also performed to assess model consistency and generalization across different training and validation folds.

### 6. Hyperparameter Optimization

GridSearchCV was applied to optimize the Support Vector Machine using five-fold stratified cross-validation.

**Best SVM Parameters:**

| Parameter | Best Value |
|---|---|
| Kernel | RBF |
| C | 1 |
| Gamma | scale |

**Best Cross-Validation Macro F1-Score: 0.9768 (97.68%)**

### 7. Feature Importance

Permutation Feature Importance was used to identify input attributes that contributed to the model's predictive performance.

**Top Influential Features:**

| Rank | Feature | Mean Importance |
|---:|---|---:|
| 1 | Spongiosis | 0.0362 |
| 2 | Fibrosis of the papillary dermis | 0.0324 |
| 3 | Itching | 0.0322 |
| 4 | Follicular papules | 0.0290 |
| 5 | Perifollicular parakeratosis | 0.0286 |
| 6 | Scaling | 0.0242 |

These results represent predictive feature importance and do not establish medical causation.

## Model Performance Comparison

The following table presents the mean five-fold stratified cross-validation results on the training dataset.

| Algorithm | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 97.94% | 97.68% |
| Support Vector Machine | 97.94% | 97.68% |
| Random Forest | 97.94% | 97.30% |
| K-Nearest Neighbors | 97.26% | 97.01% |
| Gradient Boosting | 96.57% | 95.89% |
| Decision Tree | 95.21% | 94.84% |
| Gaussian Naive Bayes | 89.72% | 87.76% |

Logistic Regression and Support Vector Machine achieved the joint highest mean Macro F1-score of 97.68%.

Support Vector Machine was selected as the preferred candidate after considering cross-validation results and held-out test performance.

## Final Model Results

**Selected Model: Support Vector Machine (SVM)**

**Kernel: RBF**

The optimized SVM achieved the following results on the held-out testing dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 97.30% |
| Macro Precision | 97.22% |
| Macro Recall | 97.22% |
| Macro F1-Score | 96.97% |

The optimized SVM correctly classified **72 out of 74 testing records**.

## Clinical Recommendations

Based on the dataset analysis and model interpretation, the following suggestions are proposed for doctors:

1. **Clinical Feature Assessment:** Carefully document symptoms such as itching, scaling and follicular papules during initial examinations.
2. **Histopathological Examination:** Consider features such as spongiosis and fibrosis of the papillary dermis alongside clinical observations when histopathological assessment is indicated.
3. **Early Identification Support:** Explore machine learning predictions as preliminary decision-support information.
4. **Further Investigation:** Review uncertain predictions carefully and conduct additional clinical examinations where necessary.
5. **Clinical Confirmation:** Ensure that predictions are evaluated by qualified dermatologists.
6. **Continuous Evaluation:** Validate the model using larger and more diverse patient datasets before considering real-world clinical applications.

## Challenges Addressed

- Handling hidden missing values represented by `?`.
- Managing imbalanced target classes.
- Handling different feature scales.
- Selecting suitable classification algorithms.
- Evaluating model consistency using stratified cross-validation.
- Optimizing hyperparameters using GridSearchCV.
- Interpreting model behaviour using permutation importance.
- Working with a relatively small dataset.
- Evaluating the limitations of model generalization.

## Project Structure

```text
Skin-Disorder-Prediction/
│
├── Skin Disorder Prediction.ipynb
├── dataset_35_dermatology (1).csv
├── README.md
└── requirements.txt
```

**Note:** The notebook expects the dataset file named `dataset_35_dermatology (1).csv` in the same directory as the notebook. If you use a different filename, update the dataset path in the notebook accordingly.

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/Skin-Disorder-Prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Skin-Disorder-Prediction
```

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Step 4: Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Run the Project

Open `Skin Disorder Prediction.ipynb` and execute the cells sequentially.

Ensure that the dataset is placed in the same directory as the notebook.

## Project Limitations

- **Limited Dataset Size:** The dataset contains only 366 patient records and may not represent the diversity of the wider population.
- **Class Imbalance:** Class 6 contains only 20 records, limiting the reliability of its performance assessment.
- **Limited Generalization:** Model performance on external patient populations has not been established.
- **Feature Dependency:** Predictions depend on the provided clinical and histopathological attributes.
- **Clinical Validation:** The model has not undergone prospective clinical validation or assessment by qualified dermatologists.
- **Interpretability:** Permutation importance indicates predictive contribution but does not explain the full reasoning behind individual predictions.

## Future Scope

- Collect larger and more diverse dermatology datasets.
- Improve representation of minority disease classes.
- Explore advanced model optimization techniques.
- Integrate Explainable AI methods such as SHAP.
- Perform external validation using independent patient datasets.
- Collaborate with qualified dermatologists for clinical evaluation.
- Develop a user-friendly application for healthcare professionals.
- Establish continuous model performance monitoring.

## Important Medical Disclaimer

This project is developed for educational and research purposes only.

The model is an experimental multiclass classification prototype. Its predictions must not be used as independent medical diagnoses or as a replacement for professional dermatological examination.

Clinical decisions must be made by qualified healthcare professionals. External validation and appropriate clinical assessment are required before any real-world medical application.

## Author

**K. Prasanth Sai**

B.Tech – Computer Science and Engineering (Artificial Intelligence & Machine Learning)

Data Science and Machine Learning Project

---

⭐ If you find this project useful, consider giving the repository a star!
