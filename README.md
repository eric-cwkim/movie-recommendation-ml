# Milestone2_team16
Milestone2_team16


# Movie Recommendation & Rating Prediction

This repository contains the code for Milestone 2 project of the MADS program.  
We implemented both Supervised Learning and Unsupervised Learning pipelines to build a movie rating prediction model and a recommendation system.

This was a three-person team project at the University of Michigan (SIADS 696, 2025). This repository is a cleaned-up copy of the [original team repository](https://github.com/inni-is-free/Milestone2_team16).

## Data Reproducibility Notice
```
To ensure reproducibility and consistent results in both unsupervised and supervised learning models, this project uses a frozen version of the final dataset: df_final_frozen_62188.csv.

Although the same codebase can generate a different number of records (e.g., 62,348 rows) due to updates in upstream sources (OMDB/MovieLens), we fix the dataset snapshot to 62,188 movies. This version has been validated and used throughout our modeling pipeline.

We strongly advise against regenerating the dataset from scratch, as it may cause inconsistencies in modeling results.

** Note **

The .ipynb files included in this repository are original and executable.
However, to meet repository size limitations, heavy files such as trained model pickle files (.pkl) and large datasets (e.g., rating.csv) are not included directly here.
Instead, we have:

Provided sample or placeholder files in appropriate directories to maintain reproducibility structure

Uploaded the complete datasets and models to Google Drive.


```


## Directory Structure
```
1. Data_preparation/
└── df_final_frozen_62188.csv

2. Supervised learning_modeling/
├── supervised_pipeline.py
├── SL_1_SMOTE_4Model(RF, XGBoost, LogiReg,KNN).ipynb
├── SL_2_SMOTE_XGBoost_Hyper_tunning_4Model_Ensemble_Acc_0.6788_F1_0.6695.ipynb
├── SL_3_NoSMOTE_XGBoost_Hyper_tunning_4Model_Ensemble_Acc_0.6897_F1_0.6619.ipynb
└── SL_4_SMOTE_XGBoost(Hyper)_KNNRemoved_3Model_Ensemble_Acc_0.6922_F1_0.6677.ipynb

3. Unsupervised learning_modeling/
├── UL_1_cluster_analysis_Kmeans_3d.ipynb
└── UL_2_cluster_analysis_DBSCAN_Failure Case.ipynb

requirements.txt
README.md
```

## Features
```
- Text vectorization using `SentenceTransformer('all-mpnet-base-v2')`
- Multi-hot encoding of genres, actors, directors, etc.
- SMOTE for class imbalance handling
- Model evaluation with ROC, PR, and calibration curves
```

## Models Used for Supervised Learning
```
RandomForest
XGBoost (with tuning)
LogisticRegression
KNN (excluded in final version)
Model Ensemble (VotingClassifier)
```

## Models Used for Unsupervised Learning
```
KMeans Clustering
DBSCAN
```

## Visualization Outputs
```
This project includes:
Confusion matrix
Feature importance plots
ROC / PR / Calibration curves
Model performance comparison bar chart
```


## Reproducibility Notes
```
Python version: 3.9
Random seeds are fixed for consistent results
SMOTE-resampled data is cached (optional)
Model directories in this checkout: saved_models_1/ through saved_models_4/ under 2. Supervised learning_modeling/
```

## Requirements
```
Install dependencies:
pip install -r requirements.txt
```


## Limitations
- Imputation, category selection, and feature scaling were fitted before the train/test split, so the reported scores may be optimistic. A next step is to fit them on the training data only.
- The pinned `transformers` and `tokenizers` versions conflict, so the environment needs updated pins before a full re-run.

## Team and roles
- Eric Kim: project management, data collection, and schedule management
- Younghoon Oh: supervised learning model development and visualization
- Shin Choo: unsupervised learning model development and visualization
- All members: proposal and final report
