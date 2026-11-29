# SMS Spam Detection

A Python machine-learning project that classifies SMS text messages as **spam** or **ham** (not spam).

## Project Overview

The notebook loads the SMS Spam Collection dataset, cleans and prepares the text, converts messages into numerical word-count features, trains a Multinomial Naive Bayes classifier, evaluates it, and tests it with a custom message.

## Dataset

The project uses `spam.csv`, containing the following main columns:

| Column | Description |
|---|---|
| `v1` | Message label: `ham` or `spam` |
| `v2` | SMS message text |

The original dataset has 5,572 rows. It includes 4,825 ham messages and 747 spam messages. The CSV is read using the `latin-1` encoding because it is not encoded in UTF-8.

## Workflow

1. Load the CSV file with pandas.
2. Display and inspect the dataset.
3. Count ham and spam messages.
4. Check and remove duplicate records.
5. Convert message text to lowercase.
6. Remove punctuation.
7. Analyze the most common words in spam messages.
8. Convert labels into numerical values:
   - `ham` → `0`
   - `spam` → `1`
9. Split the data into training and test sets.
10. Convert text to bag-of-words features using `CountVectorizer`.
11. Train a `MultinomialNB` classifier.
12. Measure model accuracy.
13. Predict whether a custom message is spam or ham.

## Technologies Used

- Python
- pandas
- Matplotlib
- scikit-learn
- Jupyter Notebook

## Installation

From the project folder, create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install pandas matplotlib scikit-learn jupyter
```

## Running the Project

1. Open the project folder in VS Code.
2. Open `spam.ipynb`.
3. Select the `.venv` Python environment as the notebook kernel.
4. Run the notebook cells from top to bottom.

## Key Implementation Details

### Loading and cleaning

```python
import pandas as pd
import string

df = pd.read_csv("spam.csv", encoding="latin-1")
df = df.drop_duplicates()

df.v2 = df.v2.str.lower()
df.v2 = df.v2.str.translate(
    str.maketrans("", "", string.punctuation)
)
```

### Preparing labels

```python
X = df.v2
Y = df.v1.map({"ham": 0, "spam": 1})
```

### Splitting the dataset

```python
from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)
```

After duplicate removal, this produces 4,113 training rows and 1,029 test rows.

### Converting text to word counts

```python
from sklearn.feature_extraction.text import CountVectorizer

vec = CountVectorizer()
X_train = vec.fit_transform(X_train)
X_test = vec.transform(X_test)
```

`CountVectorizer` converts each message into a numerical vector containing word frequencies. The notebook's training data produced a vocabulary of 8,382 words.

### Training and evaluating

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

model = MultinomialNB()
model.fit(X_train, Y_train)

pred = model.predict(X_test)
accuracy = accuracy_score(Y_test, pred)
print(accuracy)
```

The model achieved approximately **98.35% accuracy** on the test set.

## Predicting a New Message

```python
msg = [
    "Congrats, You are hired! "
    "Please send your bank details to claim your prize."
]

pred = model.predict(vec.transform(msg))
print("Spam" if pred[0] == 1 else "Not spam")
```

The input must be passed to `transform()` as a list of strings, not as a nested list.

## Model Limitations

- The dataset is imbalanced: there are substantially more ham messages than spam messages.
- Accuracy alone does not show how well spam messages are detected.
- The bag-of-words approach ignores word order and grammar.
- Punctuation is removed, but the notebook does not remove numbers or perform stemming.

For a more complete evaluation, add:

```python
from sklearn.metrics import classification_report, confusion_matrix

print(confusion_matrix(Y_test, pred))
print(classification_report(Y_test, pred))
```

## Project Structure

```text
Spam detection/
├── spam.csv
├── spam.ipynb
└── README.md
```

## License

This project is for educational purposes.
