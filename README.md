# Financial Fraud Detection Analysis: A Machine Learning Approach

## 1. Project Overview
This project addresses the critical challenge of securing mobile money ecosystems by detecting fraudulent transactions using machine learning. Using the PaySim dataset—a high-fidelity simulator of mobile money transactions—I analyzed a massive scale of over 5.4 million records to distinguish between legitimate behavior and fraudulent patterns.

The workflow transitions from Exploratory Data Analysis (EDA) and Memory Optimization to a comparative study between Linear Baseline models and Ensemble Learning architectures.

## 2. Dataset & Optimization Strategy
* **Scale:** 5,420,481 rows | 27 columns.
* **Class Imbalance:** Highly skewed distribution with only 1.12% fraud occurrences.
* **Memory Engineering:** The raw dataset consumed 1.1GB+ of RAM. By implementing Numeric Downcasting (e.g., float64 to float32), I reduced the memory footprint by 57.4% (to 475MB), significantly accelerating training times.

## 3. Behavioral Insights (EDA)
Analysis revealed distinct "fraud fingerprints" that guided the feature selection process:
* **High-Risk Channels:** Fraud is almost exclusively concentrated in TRANSFER and CASH_OUT transaction types.
* **The "Drain" Pattern:** Fraudsters typically attempt to liquidate the entire available balance in a single transaction.
* **Value Variance:** Fraudulent amounts are typically 15–20 times higher than standard user averages.

## 4. Technical Methodology
### A. Preprocessing Pipeline
* **Encoding:** Converted categorical transaction types into numerical formats via Label Encoding.
* **Balancing:** Addressed the severe 1.12% imbalance using Random Undersampling to create a robust training set of 97,066 samples.
* **Scaling:** Standardized features using StandardScaler to ensure coefficients remained stable during training.

### B. Machine Learning Architecture
1. **Logistic Regression (Baseline):** Used to establish a performance floor for linear separability.
2. **Random Forest (Advanced):** Implemented to capture complex, non-linear relationships and reduce overfitting through ensemble voting.

## 5. Performance Evaluation
Models were evaluated primarily on Recall (Sensitivity) to ensure maximum detection of fraudulent events, as the cost of a "Missed Fraud" (False Negative) is significantly higher than a false alarm.

| Metric | Logistic Regression | Random Forest (Champion) |
| :--- | :--- | :--- |
| **Recall (Catch Rate)** | Strong Recall | **97.5%** |
| **F1-Score** | Lower | **0.71** |
| **Precision** | Poor (High False Positives) | **High** |

## 6. Conclusion
The study concludes that the Random Forest classifier is the superior architecture for this domain, providing a 97.5% detection rate. By focusing on behavioral triggers like account draining and high-risk channels, financial institutions can implement these models to prevent massive financial losses in real-time.

---
**Author:** Ukonu Fortune  
**Tools:** Python (Pandas, Scikit-Learn), Matplotlib, Seaborn  
**Dataset Source:** [PaySim on Kaggle](https://www.kaggle.com/datasets/ealopezrojas/paysim1)
