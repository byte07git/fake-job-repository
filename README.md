# Fake Job Posting Detector

A machine learning model that detects fraudulent job postings — 
a real problem faced by students and job seekers in India.

## Problem Statement
Thousands of fake job postings circulate on job portals every day, 
targeting students and freshers. This model automatically detects them.

## Tech Stack
- Python, Pandas, Scikit-learn
- TF-IDF Vectorizer
- Naive Bayes → upgraded to Random Forest
- SMOTE (to handle imbalanced data)

## Results
| Model | Accuracy | Fake Job Recall |
|-------|----------|-----------------|
| Naive Bayes | 96.78% | 37% |
| Random Forest + SMOTE | 98.04% | 62% |

## Dataset
[Fake Job Postings - Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
17,880 job postings (866 fake, 17,014 real)

## Key Learnings
- Handled imbalanced dataset using SMOTE
- Compared multiple ML models
- Improved recall from 37% to 62%
