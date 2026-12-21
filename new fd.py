# Install dependencies (comment out commands not needed in some setups)
#!pip install kagglehub pandas numpy scikit-learn nltk wordcloud matplotlib datasets transformers torch joblib

import kagglehub
import os

# Step 1: Download dataset using kagglehub (memory efficient, no zip/unzip overhead)
dataset_path = kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset")
print("Path to dataset files:", dataset_path)

# Step 2: Minimal imports for core data processing
import pandas as pd, numpy as np, re, string
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Step 3: Load only required columns into memory (title, text)
true = pd.read_csv(os.path.join(dataset_path, 'True.csv'), usecols=['title','text'])
fake = pd.read_csv(os.path.join(dataset_path, 'Fake.csv'), usecols=['title','text'])
true['label'] = 0  # REAL=0
fake['label'] = 1  # FAKE=1

# Concatenate and clean up
df = pd.concat([true, fake], ignore_index=True)
df['text'] = df['text'].fillna("").astype(str)

# Step 4: Preprocess text with efficient cleaning
stop_words = set(stopwords.words('english'))
lem = WordNetLemmatizer()

def clean_text(tx):
    tx = tx.lower()
    tx = re.sub(r"http\S+|www\S+", " ", tx)
    tx = tx.translate(str.maketrans("", "", string.punctuation))
    toks = [lem.lemmatize(t) for t in word_tokenize(tx) if t.isalpha() and t not in stop_words]
    return " ".join(toks)

df['clean'] = df['text'].apply(clean_text)
df = df[df['clean'].str.len() > 0].reset_index(drop=True)

# Step 5: Visualize class distribution (can be skipped to save memory)
# Minimal version:
# print(df['label'].value_counts())

# Step 6: Split dataset for train/val/test
from sklearn.model_selection import train_test_split
X_train, X_temp, y_train, y_temp = train_test_split(df['clean'].values, df['label'].values, test_size=0.2, random_state=42, stratify=df['label'].values)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Step 7: Efficient Vectorization (HashingVectorizer uses fixed memory, unlike TF-IDF)
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

vec = HashingVectorizer(n_features=2**17, alternate_sign=False, norm=None)  # Smaller dictionary, fixed RAM
X_tr = vec.transform(X_train)
X_vl = vec.transform(X_val)
X_te = vec.transform(X_test)

clf = LogisticRegression(max_iter=100)
clf.fit(X_tr, y_train)
preds = clf.predict(X_te)
print(classification_report(y_test, preds, digits=4))
print("Accuracy:", accuracy_score(y_test, preds))

# Step 8: Lightweight Transformer Model
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

# Use a smaller model for memory savings
MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def to_ds(texts, labels):
    return Dataset.from_pandas(pd.DataFrame({"text": list(texts), "label": list(labels)}))

ds_train = to_ds(X_train, y_train).select(range(1000))  # Limit samples for quick (low-mem) test
ds_val   = to_ds(X_val, y_val).select(range(200))
ds_test  = to_ds(X_test, y_test).select(range(200))

def tok_fn(batch):
    return tokenizer(batch["text"], truncation=True, max_length=128)  # Use shorter max_length

ds_train = ds_train.map(tok_fn, batched=True)
ds_val   = ds_val.map(tok_fn, batched=True)
ds_test  = ds_test.map(tok_fn, batched=True)

# Model: DistilBERT for less RAM/VRAM
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

training_args = TrainingArguments(
    output_dir="./models/bert_ckpt",
    eval_strategy="epoch",          # <-- OLD NAME
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=50,
    load_best_model_at_end=True
    # remove metric_for_best_model if still error
    # remove report_to if still error
)

trainer = Trainer(
    model=model,
    args=training_args,       # <-- Use the same variable name as created above
    train_dataset=ds_train,
    eval_dataset=ds_val,
    tokenizer=tokenizer,
)

trainer.train()
metrics = trainer.evaluate(ds_test)
print(metrics)
