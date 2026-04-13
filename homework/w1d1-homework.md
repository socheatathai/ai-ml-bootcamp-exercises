## Exercise A: Classify Real-World ML Problems

| Scenario                                            | Problem Type   | Input Features                                    | Output                             |
| --------------------------------------------------- | -------------- | ------------------------------------------------- | ---------------------------------- |
| Predict whether a loan applicant will default       | Classification | Income, credit score, employment history          | Default / No default               |
| Forecast next month's energy consumption for a city | Regression     | Historical energy usage, weather data, population | Energy consumption (numeric value) |
| Group customers by purchasing behavior              | Clustering     | Purchase history, frequency, spending amount      | Customer segments/groups           |
| Detect fraudulent credit card transactions          | Classification | Transaction amount, location, transaction time    | Fraud / Not fraud                  |
| Generate product descriptions from an image         | Generative     | Product image, object features                    | Text description                   |
| Predict the severity (1–5) of a patient's condition | Classification | Symptoms, vital signs, medical history            | Severity level (1–5)               |

---

## Exercise B: Map the ML Lifecycle

### 1. Problem Definition

The goal is to predict whether ER patients are at high risk of being readmitted within 30 days. This helps doctors and hospital staff take preventive actions. A good model should correctly identify high-risk patients to reduce readmissions.

### 2. Data Collection

The hospital can collect historical patient records such as admission history, diagnoses, treatments, and demographics. Data from the past several years should be used to ensure enough examples. Electronic health records (EHR) will be the main source.

### 3. EDA & Preprocessing

Medical data may have missing values, inconsistent formats, or errors. We need to clean the data, handle missing values, and convert categorical data like diagnosis codes into numerical features. We also check for class imbalance since fewer patients may be readmitted.

### 4. Model Training

Start with simple models like logistic regression or decision trees for interpretability. In healthcare, understanding why a prediction is made is important. More complex models can be tried later if needed.

### 5. Evaluation

Accuracy alone may be misleading if readmissions are rare. Metrics like precision, recall, and F1-score are better. Recall is especially important to ensure high-risk patients are not missed.

### 6. Deployment

The model can be integrated into the hospital system and provide risk scores to doctors or nurses. It should be shown alongside patient information so healthcare workers can make informed decisions.

### 7. Monitoring

The model should be monitored over time to detect performance drops. Changes in patient population, treatments, or hospital procedures may affect accuracy. Regular retraining may be needed.

---

## Exercise C: AI vs ML vs Deep Learning

1. A chess engine that evaluates positions using a hand-crafted evaluation function
   → Rule-based AI
   Because the logic is explicitly programmed by humans rather than learned from data.

2. A spam filter trained on 10 million labeled emails using random forest
   → Classical ML
   Because it learns patterns from labeled data using a machine learning algorithm.

3. GPT-4 generating text responses
   → Deep Learning
   Because it uses large neural networks trained on massive text data.

4. Netflix's collaborative filtering recommendation engine
   → Classical ML
   Because it uses mathematical models to learn user preferences from data.

5. A thermostat that adjusts temperature based on time-of-day rules
   → Rule-based AI
   Because it follows predefined rules without learning from data.

6. A CNN that detects tumors in medical images
   → Deep Learning
   Because it uses neural networks designed for image processing.

7. A decision tree that approves/rejects credit card applications based on features
   → Classical ML
   Because it is trained on data to learn decision rules.
