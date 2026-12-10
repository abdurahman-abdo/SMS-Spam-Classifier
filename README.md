# SMS Spam Classifier

This SMS Spam Classifier trains a machine learning model on labeled data sourced from hugging face to predict the likelihood of a message being a spam or ham *(not-spam)*. The model's hyper parameters were carefully selected through multiple experiments, and the final output was saved using `joblib`.

## 1. Overview
The SMS Classifier is a spam detection tool designed to reduce susceptibility to spam across messaging and social platforms. You can easily import it into your project to evaluate and flag any text as spam (see **[Section 6: Usage](#6-usage)** for model usage steps).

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
How was the dataset prepared and what preprocessing was performed.

### 3.2 Text Representation
How was TF-IDF used to convert text into numerical features.

### 3.3 Model Development
My from-scratch implementation and Scikit-learn implementation.

### 3.4 Hyperparameter Experiments
What parameters were tested, how were configurations compared, and how was the final model selected.

## 4. Model Evaluation
- Which evaluation metrics were used?
- What were the final results?
- What did the confusion matrix reveal?
- What were the model's limitations?

## 5. Installation and Setup
Explanation on how someone can install the dependencies and prepare the project locally.

## 6. Usage
Explanation on how someone can load the saved model and make a prediction.

## 7. Technologies Used
List of the main libraries and tools used.

## 8. Acknowledgements and Dataset
Credit the dataset source and any relevant references.
