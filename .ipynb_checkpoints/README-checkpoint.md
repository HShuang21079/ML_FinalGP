# Movie Review Sentiment Analysis using Word Embeddings

## Project Overview

Movie reviews contain rich emotional expressions, and understanding sentiment is a fundamental task in Natural Language Processing (NLP).  
In this project, we:

- Load and preprocess IMDB movie review data  
- Tokenize text and convert words into numerical sequences  
- Use **Embedding + GlobalAveragePooling + Dense(sigmoid)** neural network  
- Train the model to classify review sentiment  
- Evaluate model performance on a held-out test set  
- Visualize training and validation accuracy curves  

This repository contains all the code, trained model, and documentation needed to reproduce the results.

---

## Model Architecture

We use a lightweight neural network built with TensorFlow/Keras:

1. **Embedding Layer**  
   - Vocabulary size: 10,000  
   - Embedding dimension: 100  

2. **GlobalAveragePooling1D**  
   - Converts variable-length sequences into fixed-length vectors  
   - Reduces overfitting  

3. **Dense Layer (sigmoid)**  
   - Outputs sentiment probability (positive vs negative)

This model trains extremely fast and achieves strong accuracy while remaining simple and interpretable.

---

## Dataset

We use the **IMDB dataset** provided directly by `keras.datasets.imdb`.  
It contains:

- **25,000** training reviews  
- **25,000** test reviews  
- Labels:  
  - `0` = negative review  
  - `1` = positive review  

The dataset is already tokenized and indexed based on word frequency, making it easy to process.

---

## Project Results

### **Test Accuracy**
The trained model achieves:

```
Test Accuracy: ~0.878
```

This is a strong result for a lightweight model without pre-trained embeddings.

---

### Training & Validation Accuracy Curve

(Insert the image you generated here)

Example:

```
![Accuracy Curve](accuracy_plot.png)
```

You can save your accuracy plot as `accuracy_plot.png` and upload it to GitHub so it renders correctly.

---

## How to Run This Project

### **1. Install Dependencies**

Create and activate an environment, then install required packages:

```bash
pip install -r requirements.txt
```

Or manually install:

```bash
pip install tensorflow keras numpy pandas matplotlib scikit-learn nltk
```

---

### **2. Open Jupyter Notebook**

```bash
jupyter notebook
```

Then open:

```
sentiment_analysis.ipynb
```

---

### **3. Run All Cells**

The notebook will:

- Load IMDB dataset  
- Preprocess text  
- Build and train the model  
- Evaluate accuracy  
- Save the trained model as `sentiment_model.h5`

---

### **4. Optional: Test Custom Sentences**

The notebook contains code allowing you to input your own text, such as:

```python
predict_sentiment("This movie was absolutely fantastic!")
```

---

## Team Members

| Name          | NetID   |
|---------------|---------|
| **Shuai He**  | sh8349  |
| **Max Zhang** | yz12020 |
| **Shiyue Zhu** | sz4911 |

---

## File Structure

```
movie_sentiment_project/
│
├── sentiment_analysis.ipynb
├── sentiment_model.h5
├── accuracy_plot.png       (optional but recommended)
├── requirements.txt
└── README.md
```

---