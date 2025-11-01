# The Significance of Data Labeling and the Role of Snorkel in Enhancing Machine Learning

In the realm of machine learning (ML) and artificial intelligence (AI), data is the bedrock upon which models are built and refined. However, raw data, while abundant, often lacks the structure and organization necessary for effective learning. This is where data labeling comes into play. Data labeling is the process of annotating or tagging data points with relevant metadata or labels, providing context and meaning to otherwise unstructured information. This process is crucial for numerous reasons, and its importance cannot be overstated in the development and deployment of ML models.

- **Foundation for Learning:** Labeled data serves as the training material for ML algorithms. Supervised learning, one of the most prevalent paradigms, relies heavily on labeled datasets to learn the relationship between input features and target outputs. Without accurately labeled data, ML models would struggle to generalize patterns and make predictions effectively.

- **Ground Truth & Evaluation:** Data labeling facilitates the creation of ground truth datasets, which are essential benchmarks for evaluating model performance and accuracy.

- **Insight Extraction:** Labeled data enables domain-specific knowledge discovery — from customer sentiment analysis to clinical risk prediction — driving innovation and data-driven decision making.

Despite its importance, manual data labeling is labor-intensive, costly, and prone to human bias. This is where **Snorkel** becomes revolutionary.

---

##  Snorkel: Programmatic Data Labeling for Efficient ML Pipelines

`Snorkel` is a weak-supervision framework that allows practitioners to **generate training labels programmatically** using labeling functions, heuristics, and other noisy sources. Instead of manually labeling thousands of data points, Snorkel uses these weak signals to build probabilistic label models that aggregate and denoise the results — producing a high-quality labeled dataset efficiently.

In this project, we extended the core Snorkel concepts to **IMDb sentiment classification**, covering the complete journey from weak supervision to data augmentation and slicing.

---

##  Project Overview: IMDb Sentiment Analysis with Snorkel

We replicate the essence of Snorkel’s “Spam Tutorial” pipeline (Labeling → Augmentation → Slicing) using the **IMDb movie reviews dataset** for sentiment classification.

###  Dataset
- **Source:** IMDb Dataset (50,000 movie reviews)
- **Labels:** Positive (1) / Negative (0)
- **Format:** CSV with columns `review` and `sentiment`

---

##  Notebook Structure

| Notebook | Title | Description |
|-----------|--------|-------------|
| **01_sentiment_labeling_tutorial.ipynb** | *Weak Supervision with Snorkel Labeling Functions* | Builds labeling functions to automatically classify IMDb reviews as positive or negative. Introduces Snorkel LFApplier, label aggregation (majority vote / LabelModel), and visualization of weak label distribution. |
| **02_sentiment_data_augmentation_tutorial.ipynb** | *Text Augmentation using Snorkel Transformation Functions (NorCal)* | Demonstrates synonym-replacement data augmentation using `wordnet` and Snorkel’s TFs. Retrains the model on augmented data and compares performance with the baseline model. |
| **03_sentiment_data_slicing_tutorial.ipynb** | *Model Evaluation using Snorkel Slicing Functions* | Identifies meaningful data slices (e.g., negations, short reviews, high emotion reviews), evaluates model performance across slices, and analyzes where the model under- or over-performs. |

---

##  Technical Stack

| Category | Tools / Libraries |
|-----------|-------------------|
| **Language** | Python 3.12 |
| **Core Libraries** | pandas, numpy, matplotlib, seaborn |
| **ML Frameworks** | scikit-learn (Logistic Regression, TF-IDF Vectorizer) |
| **Weak Supervision** | Snorkel 0.9.9 (Labeling Functions, Transformation Functions, Slicing Functions) |
| **NLP Utilities** | nltk (WordNet for synonym generation) |
| **Model Persistence** | joblib |
| **Visualization** | seaborn & matplotlib for metrics and comparison plots |

---

##  Workflow Summary

1. **Data Loading & Cleaning**  
   - Remove HTML tags, punctuation, and extra spaces  
   - Convert text to lowercase and store in `cleaned_review`

2. **Weak Label Generation**  
   - Define positive and negative keyword-based labeling functions  
   - Apply Snorkel’s `PandasLFApplier` to create a label matrix  
   - Combine weak labels using majority vote fallback (ARM-compatible)  

3. **Data Augmentation (using NorCal TFs)**  
   - Apply synonym replacement via WordNet to expand dataset  
   - Merge augmented data with original samples  
   - Retrain Logistic Regression model on augmented corpus  

4. **Slicing for Performance Monitoring**  
   - Create slices (e.g., negation, short review, exclamation usage)  
   - Evaluate model accuracy and F1 per slice  
   - Visualize slice-level performance and delta improvements  

5. **Model Comparison & Export**  
   - Compare baseline vs augmented model performance  
   - Save models (`.pkl`) and TF-IDF vectorizers in `data/`  

---

##  Example Results (Sample)

| Model | Accuracy | F1-Score |
|--------|-----------|----------|
| **Baseline IMDb Model** | 0.874 | 0.872 |
| **Augmented Model (NorCal TFs)** | 0.892 | 0.889 |
| **Δ Improvement** | +1.8% | +1.7% |

---

##  Key Takeaways

- Snorkel drastically reduces manual labeling effort.  
- Weak supervision can produce high-quality training labels at scale.  
- Data augmentation improves generalization on unseen text.  
- Slicing enables targeted error analysis and fairness monitoring.  
- The end-to-end workflow bridges research prototypes with deployable ML pipelines.

---

##  Installation

```bash
conda create -n snorkel_env python=3.12 -y
conda activate snorkel_env
pip install -r requirements.txt