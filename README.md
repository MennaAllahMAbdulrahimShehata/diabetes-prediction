# Diabetes Prediction | توقع الإصابة بالسكر

Predicting diabetes from eight routine measurements (Pima Indians Diabetes dataset, 768 rows), with a bilingual Streamlit demo.

> Educational project. Not a medical tool.

## Results on unseen data (154 cases)

| Metric | Value |
|---|---|
| Accuracy | 0.73 (always guessing "no": 0.65) |
| Precision | 0.60 |
| Recall | 0.70 |
| F1 | 0.65 |
| ROC AUC | 0.81 |

Best model: Logistic Regression, chosen by 5-fold cross-validation (ROC AUC 0.844) over Random Forest, Gradient Boosting and SVM.

## What I handled
- Zeros in glucose, blood pressure, skin thickness, insulin and BMI are missing values (insulin: 374 of 768).
- Imputation and scaling sit inside the pipeline, so nothing leaks from validation data.
- Class imbalance (35% positive) is handled with balanced class weights.

## Run it
```bash
pip install -r requirements.txt
python -m src.train        # train and print metrics
streamlit run app.py       # demo
jupyter notebook notebooks/diabetes_prediction.ipynb
```

## Limitations
Small dataset, one population (women aged 21+ of Pima heritage), and the model score is not a calibrated probability.

---

<div dir="rtl">

## بالعربي
مشروع بيتوقع الإصابة بالسكر من ثمانية قياسات بسيطة، ومعاه تطبيق Streamlit بالعربي والإنجليزي.

**النتايج على بيانات جديدة:** الدقة 73% (مقابل 65% لو خمّنا "لا" دايمًا)، والـ recall حوالي 70%، يعني الموديل بيلاقي 7 من كل 10 مصابين.

**أهم خطوة:** الأصفار في بعض الأعمدة قيم مفقودة مش قياسات حقيقية، فبنعوضها بالوسيط.

**التشغيل:** نفس الأوامر اللي فوق.

**القيود:** البيانات صغيرة وتخص فئة واحدة، والمشروع تعليمي وليس أداة طبية.

</div>
