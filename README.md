# Airline Customer Satisfaction — Decision Tree Classifier

A machine learning project that predicts whether an airline passenger is **satisfied** or **neutral/dissatisfied** based on flight and service-related features, using a Decision Tree Classifier.

## 📁 Project File
- `_Decision_Tree_Airline_Customer_Satisfaction.ipynb` — Jupyter Notebook containing the full workflow: data exploration, preprocessing, model training, tuning, and evaluation.

## 📊 Dataset
The dataset contains airline passenger records with demographic info, travel details, and ratings of in-flight services, along with the target column `satisfaction` (`neutral or dissatisfied` / `satisfied`).

Key columns include:
- `Gender`, `Customer_Type`, `Age`, `Type_of_Travel`, `Class`
- `Flight_Distance`
- Service ratings: `Inflight_wifi_service`, `Food_and_drink`, `Inflight_entertainment`, `On-board_service`, `Leg_room_service`, `Baggage_handling`, `Checkin_service`, `Inflight_service`, `Cleanliness`, etc.
- `Departure_Delay_in_Minutes`, `Arrival_Delay_in_Minutes`
- `satisfaction` (target)

## 🔧 Project Workflow

### Part 1: Data Exploration and Pre-processing
- Loaded the dataset using `pandas`
- Dropped unnecessary index columns (`Unnamed: 0.1`, `Unnamed: 0`)
- Cleaned column names (replaced spaces with underscores)
- Encoded the target column `satisfaction` into binary values (`0` = neutral/dissatisfied, `1` = satisfied)
- Performed exploratory data analysis (EDA):
  - Satisfaction distribution bar chart
  - Mean satisfaction by `Gender` and `Age`
  - Mean satisfaction by `Food_and_drink` rating
  - Boxplots for `Flight_Distance` and `Checkin_service` to check for outliers
- Checked and handled missing values (dropped/filled nulls in `Arrival_Delay_in_Minutes`)

### Part 2: Model Building
- Encoded categorical features:
  - `Gender`, `Customer_Type`, `Type_of_Travel` — Label Encoding
  - `Class` — manually mapped (`Eco` = 3, `Eco Plus` = 2, `Business` = 1)
- Dropped the `id` column
- Split data into features (`x`) and target (`y`)
- Performed an 80/20 train-test split (`train_test_split`, `random_state=42`)
- Trained a baseline `DecisionTreeClassifier`
- Trained a **tuned** Decision Tree with hyperparameters to reduce overfitting:
  - `criterion='entropy'`
  - `max_depth=5`
  - `min_samples_split=10`
  - `min_samples_leaf=5`

## 📈 Results

**Baseline Decision Tree Classifier:**
| Metric | Train | Test |
|---|---|---|
| Accuracy | 1.00 | 0.925 |

**Tuned Decision Tree Classifier:**
| Metric | Train | Test |
|---|---|---|
| Accuracy | 0.904 | 0.906 |

**Baseline Model — Detailed Test Metrics:**
| Metric | Score |
|---|---|
| Accuracy | 0.925 |
| Precision | 0.910 |
| Recall | 0.918 |
| F1 Score | 0.914 |

**Confusion Matrix:**
```
[[1054   78]
 [  71  792]]
```

**Classification Report:**
```
              precision    recall  f1-score   support

           0       0.94      0.93      0.93      1132
           1       0.91      0.92      0.91       863

    accuracy                           0.93      1995
   macro avg       0.92      0.92      0.92      1995
weighted avg       0.93      0.93      0.93      1995
```

> The baseline model shows signs of overfitting (100% train accuracy vs ~92.5% test accuracy). The tuned model trades a bit of accuracy for better generalization, with train and test scores much closer together (~90%).

## 🛠️ Requirements
- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## ▶️ How to Run
1. Update the dataset file path in the notebook (currently a local Windows path) to point to your local copy of the dataset.
2. Open the notebook:
   ```bash
   jupyter notebook _Decision_Tree_Airline_Customer_Satisfaction.ipynb
   ```
3. Run all cells in order (Part 1 → Part 2) to reproduce preprocessing, training, and evaluation results.

## 📌 Notes
- The dataset file itself is **not included** in this repository — only the notebook. You will need the original CSV/TXT data file to run the notebook end-to-end.
- The target variable mapping: `0 = neutral or dissatisfied`, `1 = satisfied`.
