# Heart Disease Prediction

This program looks at facts about a person. Then it guesses: does this person have heart disease?

## The data

The data is from Kaggle:
https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

- There are 918 people.
- We know 11 things about each person, for example age, sex and cholesterol.
- The last column is `HeartDisease`. 1 means sick. 0 means not sick.

## Look at the data

Run `data_analysis.py` to draw 3 pictures of the data.

1. `01_target_distribution.png`: how many people are sick and how many are healthy.
2. `02_disease_by_category.png`: the percent of sick people in each category (sex, chest pain, ST slope, ...).
3. `03_numeric_distributions.png`: the numeric columns (healthy and sick people).

Numbers from the data:

- 508 people are sick and 410 people are healthy.
- Heart disease rate: women 26%, men 63%.
- Cholesterol is 0 for 172 people and RestingBP is 0 for 1 person. We did not change these values.

## Two methods

We use two methods from our class. We wrote both of them ourselves, without a machine learning library. We also wrote the normalization, the 5 folds and the measures ourselves (with numpy). We use scikit-learn only for the confusion matrix (`confusion_matrix`).

### 1. KNN

- We have a new person.
- We find the k people who are most like this person.
- If half or more of them are sick, the answer is "sick". If not, the answer is "not sick".

We try these numbers for k: 1, 3, 5, 7, 9, 11, 15, 21, 25.

### 2. Logistic Regression

- The program learns step by step. This is called gradient descent.
- J is a number for the error. A small J is good.
- The program stops when J almost does not get smaller.
- Lambda makes the model simple. A big lambda makes it very simple.

We try these numbers for lambda: 0, 0.1, 1, 10, 100, 1000.

## How do we test?

We use cross-validation.

1. We cut the data into 5 parts.
2. The program learns from 4 parts.
3. We test it on the other part.
4. We do this 5 times. Each time we test on a different part.
5. Every person is tested once. We count all the correct answers together.

"Accuracy" means how many answers are correct. For example, 0.873 means about 87 correct answers out of 100.

## What does the code do?

1. It reads the data and mixes the rows.
2. It changes words to numbers.
3. It puts all numbers on a similar scale.
4. It tries all values of k and lambda.
5. It finds the best k and the best lambda.
6. It makes the confusion matrix and the measures of both methods.
7. It measures the time and draws the pictures.

## Results
KNN

| k | train | cross-validation |
|---|-------|------------------|
| 1 | 1.000 | 0.832 |
| 3 | 0.917 | 0.866 |
| 5 | 0.900 | 0.864 |
| 7 | 0.892 | 0.863 |
| 9 | 0.887 | 0.861 |
| 11 | 0.882 | 0.861 |
| 15 | 0.879 | 0.869 |
| 21 | 0.882 | 0.870 |
| 25 | 0.882 | 0.873 |

Logistic Regression

| lambda | train | cross-validation |
|--------|-------|------------------|
| 0 | 0.871 | 0.856 |
| 0.1 | 0.871 | 0.856 |
| 1 | 0.871 | 0.855 |
| 10 | 0.873 | 0.858 |
| 100 | 0.871 | 0.864 |
| 1000 | 0.858 | 0.851 |

Best results:
- KNN: k = 25, accuracy = 0.873
- Logistic Regression: lambda = 100, accuracy = 0.864

More evaluation (5-fold cross-validation, best setting of each method):

Confusion matrix (the picture `09_confusion_matrix.png`: rows = hypothesized class (Y, N), columns = true class (p, n)):

| | p | n |
|---|---|---|
| **Y** | True Positives | False Positives |
| **N** | False Negatives | True Negatives |
| Column totals | P | N |

| method | TP | FP | FN | TN | P | N |
|--------|----|----|----|----|----|----|
| KNN (k = 25) | 456 | 65 | 52 | 345 | 508 | 410 |
| Logistic Regression (lambda = 100) | 457 | 74 | 51 | 336 | 508 | 410 |

Formulas:

- fp rate = FP / N
- tp rate = TP / P
- precision = TP / (TP + FP)
- recall = TP / P
- accuracy = (TP + TN) / (P + N)
- F-measure = 2 / (1/precision + 1/recall)

| method | fp rate | tp rate | precision | recall | accuracy | F-measure |
|--------|---------|---------|-----------|--------|----------|-----------|
| KNN (k = 25) | 0.159 | 0.898 | 0.875 | 0.898 | 0.873 | 0.886 |
| Logistic Regression (lambda = 100) | 0.180 | 0.900 | 0.861 | 0.900 | 0.864 | 0.880 |

## What did we learn?

- With k = 1, the program gets 1.000 on data it already knows. But it gets the lowest result on new data. This is called overfitting.
- With lambda = 1000, the model is too simple. The results go down. This is called underfitting.
- The two methods are very close. KNN is a little better: it is right for 801 people and Logistic Regression for 793 (8 people out of 918).
- Both methods have almost the same tp rate (recall), about 0.90. The fp rate of KNN (0.159) is a little smaller than the fp rate of Logistic Regression (0.180).

- Cholesterol = 0 is not a real value. It means the value is missing (172 people, and most of them are sick). We did not change it. This is probably why the theta of Cholesterol is negative (-0.227). It is probably an effect of the missing values, not a real medical link.

## Limits of this project

- We compute the mean and the standard deviation (normalization) on all the data before cross-validation. A more careful way is to compute them only on the training folds. This is a small data leakage.
- We choose k and lambda with the same cross-validation that we show as the result. So the accuracy can be a little too good.
- The time is measured only one time, so it has some noise. KNN is much slower than Logistic Regression after training, and this is clear in the picture.
- For KNN, the train accuracy is computed with the person himself as one of his neighbors. This is why k = 1 gives 1.000.

## Files

- `project.py`: the code (KNN, Logistic Regression, normalization, folds and measures written by us; scikit-learn only for the confusion matrix)
- `data_analysis.py`: the code for the pictures of the data
- `heart.csv`: the data

The pictures, in the order we explain them:

1. `01_target_distribution.png`: how many people are sick and healthy
2. `02_disease_by_category.png`: percent of sick people in each category
3. `03_numeric_distributions.png`: the numeric columns
4. `04_knn.png`: picture of the KNN results (each k)
5. `05_training.png`: picture of J while the program learns (gradient descent)
6. `06_logistic.png`: picture of the Logistic Regression results (each lambda)
7. `07_feature_weights.png`: the theta of each feature in Logistic Regression (a word column is split into one column for each value, for example `ST_Slope_Flat`)
8. `08_comparison.png`: accuracy of the best setting of both methods
9. `09_confusion_matrix.png`: confusion matrix of the best KNN and the best Logistic Regression
10. `10_metrics.png`: fp rate, tp rate, precision, recall, accuracy and F-measure of both methods
11. `11_time.png`: time to answer after training

## How to run

1. Install Python.
2. Open a terminal in the project folder.
3. Install the libraries:

```
pip install numpy pandas matplotlib scikit-learn
```

4. Run the code:

```
python data_analysis.py
python project.py
```
