# SMS Spam Classifier

This SMS Spam Classifier trains a machine learning model on labeled data sourced from hugging face to predict the likelihood of a message being a spam or ham *(not-spam)*. The model's hyper parameters were carefully selected through multiple experiments, and the final output was saved using `joblib`.

## 1. Overview
The SMS Classifier is a spam detection tool designed to reduce susceptibility to spam across messaging and social platforms. You can easily import it into your project to evaluate and flag any text as spam <!-- (see **[Section 6: Usage](#6-usage)** for model usage steps) -->.

This model was built using scikit-learn, but the whole scikit-learn implementation was first built from scratch by Python and NumPy to better understand the architecture, mathematical foundations, and underlying principles of both TF-IDF vectorization and logistic regression (see `notebooks/basics.ipynb`).

>**Disclaimer:** This model was trained on a relatively small dataset, and its predicted spam scores shouldn't be relied upon as a standalone indicator of spam. Cross-referencing results with additional models is strongly recommended.

## 2. Project Structure
Purposes of the important files and directories:
- `notebooks/basics.ipynb` -> Pure Python and NumPy implementation of the spam classifier model which achieved strong baseline accuracy, precision, and recall scores.
- `notebooks/tests.ipynb` -> Hyperparameter tuning notebook to test which of the models would perform best on unseen data from Scikit-learn based models. Final regularization and ngram range values were chosen based on the finding of this notebook.
- `notebooks/model.ipynb` -> Main notebook for the model's training, validation, and testing.
- `model/sms_classifier.joblib` -> Serialized model saved via joblib which was developed in `model.ipynb`.
- `data/sms-spam-collection.csv` -> Training dataset; see `data/README.md` for source attribution.
- `requirements.txt` -> List of direct and indirect dependencies to recreate the project environment (see **[Section 5: Installation and Setup](#5-installation-and-setup)** for setup configuration steps).

## 3. Methodology

### 3.1 Data Preparation
The data was simply downloaded from the [codesignal/sms-spam-collection repository](https://huggingface.co/datasets/codesignal/sms-spam-collection) on HuggingFace and contains two columns: `message` and `label`. The labels consist of the classes `spam` and `ham`, and were mapped to `1` and `0`, respectively, for numerical model training.

### 3.2 Text Representation
The dataset was first split into two, training and test sets, and the training dataset was further split into training and validation datasets. The aim of doing so was to produce a model that does well on unseen data. The messages were then transformed to TF-IDF vectors using both unigram and bigram tokenization for better model generalization. To avoid data leakage, inverse document frequency (IDF) weights were computed on the training data only and applied consistently to validation, test, and any new incoming messages.

### 3.3 Model Development
A baseline classifier was first developed from-scratch in Python using the underlying mathematical operations to vectorize the messages, classify the TF-IDF vectors, train the model, and validate and test it. After achieving good accuracy, precision, and recall, the workflow was re-implemented in scikit-learn where hyperparameters were tuned iteratively to decide upon the best fit.

### 3.4 Hyperparameter Experiments
The main parameters tested were ngram range and regularization strength. Results were compared based on training, validation, and test accuracy alongside F1 score. Relying on accuracy alone can be misleading since it only tells us how much the model succeeds when classifying a message as a spam but doesn't account for missed spams (false negatives).
Precision tells us how many true spams were from the messages the model predicted as spam, recall tells us how many spams the model identified from messages that were actually spam, and an F1 score summarizes both as their harmonic mean.

## 4. Model Evaluation
The model was evaluated based on accuracy, precision, recall, and F1 score across validation, and testing sets. As stated in the previous sections, different models were compared and evaluated before choosing the current one. The final performance metrics for the selected model are summarized below:

|  | Validation | Testing |
| --- | :---: | :---: |
| Accuracy | 98.21% | 98.47% |
| Precision | 0.97 | 0.98 |
| Recall | 0.95 | 0.95 |
| F1 Score | 0.96 | 0.97 |

>**Key Limitation:** Because the model was trained on a limited dataset, it may misclassify messages that have patterns not represented in the training data.

## 5. Installation and Setup
**Prerequisites:** Python 3.12 or above, git, and pip
#### **Steps:** 
**1. Clone the repo:**
```bash
git clone https://github.com/abdurahman-abdo/SMS-Spam-Classifier.git
cd SMS-Spam-Classifier
```
**2. Create and activate virtual environment**

Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Install dependencies**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

<!-- ## 6. Usage
Explanation on how someone can load the saved model and make a prediction.

## 7. Technologies Used
List of the main libraries and tools used.

## 8. Acknowledgements and Dataset
Credit the dataset source and any relevant references. -->
