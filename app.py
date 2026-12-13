"""Streamlit demo:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from src.data import FEATURES
from src.train import train

TEXT = {
    "English": {
        "title": "Diabetes risk demo",
        "warning": "Educational project, not a medical tool. The data covers women aged 21+ of Pima heritage only.",
        "button": "Predict",
        "score": "Model score",
        "high": "The model places this case in the diabetes group.",
        "low": "The model places this case in the non-diabetes group.",
        "note": "The score ranks risk; it is not a calibrated probability.",
        "quality": "How good is the model on unseen data?",
        "labels": ["Pregnancies", "Glucose (mg/dL)", "Diastolic blood pressure (mm Hg)",
                   "Skin fold thickness (mm)", "Insulin (µU/mL)", "BMI",
                   "Diabetes pedigree score", "Age"],
    },
    "العربية": {
        "title": "تجربة توقع خطر السكر",
        "warning": "مشروع تعليمي وليس أداة طبية. البيانات تخص نساء من قبيلة بيما عمرهن 21 سنة فأكثر فقط.",
        "button": "توقّع",
        "score": "درجة الموديل",
        "high": "الموديل يصنف هذه الحالة ضمن مجموعة المصابين بالسكر.",
        "low": "الموديل يصنف هذه الحالة ضمن مجموعة غير المصابين.",
        "note": "الدرجة ترتب مستوى الخطر، وليست نسبة احتمال دقيقة.",
        "quality": "ما مدى جودة الموديل على بيانات لم يرها؟",
        "labels": ["عدد مرات الحمل", "الجلوكوز (mg/dL)", "ضغط الدم الانبساطي (mm Hg)",
                   "سمك طية الجلد (mm)", "الإنسولين (µU/mL)", "مؤشر كتلة الجسم",
                   "مؤشر التاريخ العائلي للسكر", "العمر"],
    },
}
# (min, max, default, step) in the same order as FEATURES
INPUTS = [(0, 17, 1, 1), (40, 200, 110, 1), (30, 122, 72, 1), (7, 99, 25, 1),
          (14, 846, 100, 1), (18.0, 67.0, 28.0, 0.1), (0.05, 2.50, 0.40, 0.01), (21, 81, 30, 1)]


@st.cache_resource
def get_model():
    return train()


st.set_page_config(page_title="Diabetes risk demo", page_icon="🩺")
lang = st.sidebar.radio("Language / اللغة", list(TEXT))
t = TEXT[lang]
if lang == "العربية":
    st.markdown("<style>.stMain{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)

model, report = get_model()
st.title(t["title"])
st.warning(t["warning"])

with st.form("patient"):
    cols = st.columns(2)
    values = [
        cols[i % 2].number_input(label, lo, hi, default, step, key=FEATURES[i])
        for i, (label, (lo, hi, default, step)) in enumerate(zip(t["labels"], INPUTS))
    ]
    submitted = st.form_submit_button(t["button"])

if submitted:
    row = pd.DataFrame([values], columns=FEATURES)
    score = float(model.predict_proba(row)[0, 1]) if hasattr(model, "predict_proba") else None
    positive = bool(model.predict(row)[0])
    if score is not None:
        st.metric(t["score"], f"{score:.2f}")
    (st.error if positive else st.success)(t["high" if positive else "low"])
    st.caption(t["note"])

with st.expander(t["quality"]):
    st.write(report["best_model"])
    st.table(pd.DataFrame(report["test"], index=["test"]).T.round(3))
