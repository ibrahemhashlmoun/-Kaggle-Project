# Heart Disease Prediction

This program looks at facts about a person. Then it guesses: does this person have heart disease?

## The data

The data is from Kaggle:
https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

- There are 918 people.
- We know 11 things about each person, for example age, sex and cholesterol.
- The last column is `HeartDisease`. 1 means sick. 0 means not sick.

## Two methods

We use two methods from our class.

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
5. We take the average of the 5 results.

"Accuracy" means how many answers are correct. For example, 0.873 means about 87 correct answers out of 100.

## What does the code do?

1. It reads the data and mixes the rows.
2. It changes words to numbers.
3. It puts all numbers on a similar scale.
4. It tries all values of k and lambda.
5. It finds the best k and the best lambda.
6. It compares the two methods.
7. It draws the pictures.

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

## What did we learn?

- With k = 1, the program gets 1.000 on data it already knows. But it gets the lowest result on new data. This is called overfitting.
- With lambda = 1000, the model is too simple. The results go down. This is called underfitting.
- In this project, KNN is a little better than Logistic Regression.

## Files

- `project.py`: the code
- `heart.csv`: the data
- `knn.png`: picture of the KNN results
- `logistic.png`: picture of the Logistic Regression results
- `comparison.png`: accuracy of the best setting of both methods
- `time.png`: time to answer after training
- `training.png`: picture of J while the program learns

## How to run

1. Install Python.
2. Open a terminal in the project folder.
3. Install the libraries:

```
pip install numpy pandas matplotlib
```

4. Run the code:

```
python project.py
```
