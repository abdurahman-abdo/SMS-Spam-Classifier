# SMS Spam Classifier

This SMS Spam Classifier trains a machine learning model on labeled data sourced from hugging face to predict whether a message is a spam or ham *(not-spam)*. The model's hyper parameters were carefully selected through multiple experiments, and the final output was saved using `joblib`.

## 1. Overview
The SMS Classifier is a spam detection tool designed to reduce vulnerability to spam across messaging and social platforms. You can easily import it into your project to evaluate and flag any text as spam (see **[Section 6: Usage](#6-usage)** for model usage steps).

This model was built using scikit-learn, but the whole scikit-learn implementation was first built from scratch by Python and NumPy to better understand the architecture, mathematical foundations, and underlying principles of both TF-IDF vectorization and logistic regression (see `notebooks/basics.ipynb`).

>**Disclaimer:** This model was trained on a relatively small dataset, and its predicted spam scores should not be relied upon as a standalone indicator of spam. Cross-referencing results with additional models is strongly recommended.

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
The data was downloaded from the [codesignal/sms-spam-collection repository](https://huggingface.co/datasets/codesignal/sms-spam-collection) on HuggingFace and contains two columns: `message` and `label`. The labels consist of the classes `spam` and `ham`, and were mapped to `1` and `0`, respectively, for numerical model training.

### 3.2 Text Representation
The dataset was first split into two, using stratified splitting method, as training and test sets, then the training dataset was further split into training and validation datasets, aiming to produce a model that does well on unseen data. The messages were then transformed to TF-IDF vectors using both unigram and bigram tokenization for better model generalization. To avoid data leakage, inverse document frequency (IDF) weights were computed on the training data only and applied consistently to validation, test, and any new incoming messages.

### 3.3 Model Development
A baseline classifier was first developed from-scratch in Python using the underlying mathematical operations to vectorize the messages, classify the TF-IDF vectors, train the model, and validate and test it. After achieving good accuracy, precision, and recall, the workflow was re-implemented in scikit-learn where hyperparameters were tuned iteratively to decide upon the best fit.

### 3.4 Hyperparameter Experiments
The main parameters tested were ngram range and regularization strength. Results were compared based on training and validation accuracy alongside F1 score. The final model was then tested on the dedicated test set to check how effectively it had captured necessary information and weights. Since relying on accuracy alone can be misleading, especialy in imbalanced datasets, because it only measures the overall proportion of correct predictions and may conceal poor performance in detecting spam messages, precision, recall, and F1-score were also considered upon final selection.​‌
Precision tells us how many true spams were from the messages the model predicted as spam, recall tells us how many spams the model identified from messages that were actually spam, and an F1 score summarizes both as their harmonic mean.

## 4. Model Evaluation
As discussed earlier, the model was assessed based on accuracy, precision, recall, and F1 score across validation sets, and finally test sets. Multiple models were compared and evaluated before choosing the current one.​‌ The final performance metrics for the selected model are summarized below:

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

## 6. Usage
**Step 1:** Load the model using joblib
```python
trained_model = joblib.load("../models/sms_classifier.joblib")
```
**Step 2:** Prepare your test data as any form of array (pandas series, numpy array, python list)
```python
dataset = [
    # Spam samples
    "CONGRATULATIONS! You've been selected to receive a £2000 reward. Call 09012345678 now to claim your prize. T&C apply.",
    "URGENT! Your mobile number qualifies for a FREE smartphone upgrade. Reply YES to activate your offer. Limited time only!",
    "Win a luxury weekend getaway! Text HOLIDAY to 87654 now. Entry costs £1.50 per message. 18+ only.",
    "Your ringtone subscription is now active. You will be charged £4.50 per week. Reply STOP to unsubscribe.",
    
    # Ham samples
    "Hey, are you still coming over this evening? Let me know when you leave.",
    "I finished the assignment yesterday. Just need to review it before submitting.",
    "Sorry, my phone was on silent. I'll call you back when I get home.",
    "Did you remember to bring the documents we discussed yesterday?",
    "Haha that's exactly what I was thinking! Anyway, see you tomorrow morning."
]
```

**Step 3:** Make model prediction
```python
trained_model.predict(dataset)
```

And read the output: (1 - spam, 0 - ham)
***Note:*** *the output will keep the respective order of the samples in the dataset*
```python
array([1, 1, 1, 1, 0, 0, 0, 0, 0])
```

## 7. Technologies Used
- Python
- Numpy
- Pandas
- Scikit-learn
- Joblib
- Jupyter notebook
- re (regular expression)

## 8. Acknowledgements
#### Data set source:
**project_title:** SMS Spam Collection
**dataset:** sms-spam-collection.csv
**license:** cc-by-4.0
**original_link:** https://huggingface.co/datasets/codesignal/sms-spam-collection
