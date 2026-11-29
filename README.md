# Indian Cyclone Intelligence
### Cyclone Structural Stage Classification using Machine Learning

Indian Cyclone Intelligence is a machine-learning-based web application that classifies the intensity category of cyclones in the **North Indian Ocean**, covering the **Bay of Bengal (BOB)** and the **Arabian Sea (ARB)**.

The application provides an interactive dashboard for exploring historical cyclone observations, entering cyclone conditions for intensity classification, reviewing model performance, and visualizing recorded cyclone locations on a map.

> **Important:** This project classifies the intensity category associated with the supplied cyclone observation. It does **not** forecast future cyclone intensity and is not an official India Meteorological Department (IMD) warning or decision system.

---

## Project Overview

Cyclones can develop at different intensity stages. This project uses historical cyclone observations and supervised machine-learning algorithms to classify an observation into one of seven intensity categories.

The application is designed with a simple interface so users can:
- Explore the historical cyclone dataset.
- Enter cyclone-related measurements and obtain an intensity classification.
- Compare model evaluation results.
- Analyze cyclone observations through charts and tables.
- View recorded cyclone coordinates across the North Indian Ocean.

## Objectives

- Classify Indian cyclone observations into standard intensity categories.
- Study cyclone observations from the Bay of Bengal and Arabian Sea.
- Compare model performance with and without observed wind speed.
- Evaluate models using a storm-aware training and testing approach.
- Present the results through an interactive Streamlit dashboard.

## Cyclone Intensity Categories

The target variable is `grade`, which contains seven categories:

| Code | Intensity category |
|---|---|
| D | Depression |
| DD | Deep Depression |
| CS | Cyclonic Storm |
| SCS | Severe Cyclonic Storm |
| VSCS | Very Severe Cyclonic Storm |
| ESCS | Extremely Severe Cyclonic Storm |
| SuCS | Super Cyclonic Storm |

## Dataset

**Dataset file:** `data/indian_cyclone_cleaned_engineered.csv`

The supplied CSV contains 6,764 rows and 14 columns. After the training script's validation and duplicate checks, the evaluation dataset contains **6,750 observations from 381 unique cyclones**.

- **Geographical coverage:** Bay of Bengal and Arabian Sea
- **Time coverage:** 1982–2026
- **Bay of Bengal observations:** 4,647
- **Arabian Sea observations:** 2,103
- **Target column:** `grade`

### Dataset attributes

| Attribute | Description |
|---|---|
| `storm_id` | Unique cyclone identifier; used for grouping during data splitting |
| `time` | Date and time of the observation |
| `year` | Observation year |
| `basin` | Cyclone basin: BOB or ARB |
| `lat` | Latitude |
| `lon` | Longitude |
| `wind` | Observed wind speed |
| `pressure` | Central atmospheric pressure |
| `pressure_drop` | Pressure drop measurement |
| `month` | Observation month |
| `hour` | Observation hour |
| `day_of_year_sin` | Sine-transformed day of the year |
| `day_of_year_cos` | Cosine-transformed day of the year |
| `grade` | Cyclone intensity category (target) |

The project uses `storm_id` to keep observations from the same cyclone together during splitting. It is not used as a predictive input. The `time` and `year` columns are also not used as predictive inputs.

## Machine Learning Methodology

The training script compares five supervised machine-learning classifiers:

1. Random Forest
2. Extra Trees
3. Decision Tree
4. Gradient Boosting
5. HistGradientBoosting

### Data preprocessing

- Missing numerical values are handled through median imputation within the training pipeline.
- The categorical `basin` feature is encoded using one-hot encoding.
- Class imbalance is addressed through class weights or training-fold sample weights, depending on the model.
- Preprocessing is fitted within the training folds to avoid using information from validation or test data.

### Model experiments

Two feature experiments are performed:

**Experiment A – With Wind**

Uses observed wind speed along with pressure, pressure drop, location, basin, and engineered time-related features. This is the main current-observation intensity classification experiment.

**Experiment B – Without Wind**

Repeats the model comparison without the wind feature. This experiment helps evaluate how the remaining input features perform without observed wind speed.

### Avoiding data leakage

Cyclone observations are grouped by `storm_id` during the train-test split and cross-validation. This ensures that records belonging to one cyclone are not distributed across both training and test partitions.

Model selection is based on grouped cross-validation Macro F1 using training data. The held-out test set is kept separate for final evaluation.

## Model Performance

The following results are from the project's saved evaluation report.

| Metric | With Wind | Without Wind |
|---|---:|---:|
| Selected model | Random Forest | Gradient Boosting |
| Accuracy | 97.48% | 88.88% |
| Macro Precision | 98.26% | 91.46% |
| Macro Recall | 97.74% | 92.55% |
| Macro F1-score | 97.98% | 91.92% |
| Weighted F1-score | 97.46% | 88.80% |
| Balanced Accuracy | 97.74% | 92.55% |

### Evaluation split

| Partition | Observations | Unique cyclones |
|---|---:|---:|
| Training | 5,401 | 304 |
| Testing | 1,349 | 77 |
| **Total** | **6,750** | **381** |

The project also generates classification reports, confusion matrices, and a model comparison report. These files are stored in the `reports/` directory.

> **How to interpret the results:** Wind speed is closely related to cyclone intensity. Therefore, the with-wind experiment classifies the intensity associated with an observation when wind is available. The reported accuracy must not be interpreted as future forecasting accuracy. The Super Cyclonic Storm category is relatively rare, so its class-specific evaluation results should be interpreted carefully.

## Application Features

The Streamlit application contains five main sections:

### 1. Home Dashboard
- Displays total observations and unique cyclones.
- Shows the Bay of Bengal and Arabian Sea record counts.
- Displays the cyclone intensity category distribution.
- Shows the distribution of observations by basin.

### 2. Cyclone Prediction
Users can enter:
- Basin
- Latitude and longitude
- Maximum sustained wind speed
- Central pressure
- Pressure drop
- Observation date
- Observation hour

The application displays the predicted cyclone intensity category and its category code.

### 3. Model Performance
- Displays evaluation metrics for both experiments.
- Shows the selected model for each experiment.
- Provides the model comparison based on grouped cross-validation.
- Shows the storm-aware train-test split information.

### 4. Dataset Analysis
- Dataset preview
- Missing-value summary
- Intensity distribution by basin
- Wind distribution by intensity category
- Historical observations by year
- Pressure distribution

### 5. Indian Cyclone Map
- Displays recorded cyclone observation coordinates.
- Differentiates Bay of Bengal and Arabian Sea observations.
- Allows users to filter the displayed basin.

The map displays actual recorded observation points; it does not reconstruct or predict cyclone tracks.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset handling and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine-learning models and evaluation |
| Joblib | Saving and loading the trained model |
| Plotly | Interactive charts and geographical visualization |
| Streamlit | Web application and dashboard |
| Matplotlib | Evaluation visualizations |

## Project Structure

```text
cyclone-structural-stage-classification/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── indian_cyclone_cleaned_engineered.csv
│
├── models/
│   └── indian_cyclone_model.joblib
│
└── reports/
    ├── classification_report_with_wind.csv
    ├── classification_report_without_wind.csv
    ├── confusion_matrix_with_wind.csv
    ├── confusion_matrix_without_wind.csv
    ├── confusion_matrix_with_wind.png
    ├── confusion_matrix_without_wind.png
    ├── evaluation_report.txt
    ├── evaluation_summary.json
    └── model_comparison.csv
```

## Installation and Execution

Follow these steps to run the project locally on Windows.

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Open the project folder

```bash
cd cyclone-structural-stage-classification
```

### 3. Create a virtual environment

```bash
py -m venv .venv
```

### 4. Activate the virtual environment

```bash
.venv\Scripts\activate
```

### 5. Install the required libraries

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the application

The trained model is included in the repository, so you can start the dashboard directly:

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal, usually:

```text
http://localhost:8501
```

Open that URL in your browser to use the application.

### Retrain the model (optional)

If you update the dataset or want to regenerate the trained model and evaluation reports, run:

```bash
python train_model.py
```

After training completes, start or restart the application:

```bash
streamlit run app.py
```

The training script reads the dataset from the `data/` folder and saves the model and evaluation outputs in the `models/` and `reports/` folders.

## Limitations

- The model depends on the quality and coverage of the supplied historical dataset.
- The main with-wind experiment classifies the intensity associated with the entered observation; it does not predict future intensity.
- The Super Cyclonic Storm category has comparatively few observations, which can make class-specific performance less stable.
- A storm-grouped test split evaluates performance on cyclones excluded from training, but it does not establish future-year forecasting performance.
- Prediction probabilities are not displayed as confidence scores because probability calibration has not been validated.
- The map shows recorded coordinates rather than reconstructed cyclone paths.
- This is an academic project and should not be used for real-world emergency decisions. Refer to official IMD advisories and warnings for cyclone safety information.

## Future Scope

- Explore time-sequenced approaches for a separately designed future-intensity forecasting task.
- Expand and validate the dataset with additional reliable historical observations.
- Study methods for improving performance on underrepresented intensity categories.
- Add further visual analysis of cyclone development and regional patterns.

## Authors

**Sai and **
**Praneeth**

B.Tech – Computer Science and Engineering (AI & ML)

---

*Academic machine-learning project for Indian cyclone intensity classification.*
