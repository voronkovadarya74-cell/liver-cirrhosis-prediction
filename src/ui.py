import os
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

st.set_page_config(page_title="СППР: Цирроз печени", page_icon="🩺", layout="wide")
st.title("Система поддержки принятия врачебных решений (PBC)")
st.subheader("Оценка бестрансплантационной выживаемости на первичном осмотре")

with st.form("patient_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Клинический статус")
        age_years = st.number_input("Возраст (лет)", min_value=0, value=18, step=1)
        sex = st.selectbox("Пол", ["F", "M"], format_func=lambda x: "Женский (F)" if x == "F" else "Мужской (M)")
        stage = st.selectbox("Гистологическая стадия (Stage)", [1, 2, 3, 4], index=0)
        drug = st.selectbox("Терапия", ["D-penicillamine", "Placebo"])

    with col2:
        st.subheader("Осмотр и осложнения")
        edema = st.selectbox(
            "Отёки (Edema)",
            ["N", "S", "Y"],
            format_func=lambda x: {"N": "Нет (N)", "S": "Умеренные (S)", "Y": "Выраженные (Y)"}[x],
        )
        ascites = st.radio("Асцит (Ascites)", ["N", "Y"], horizontal=True)
        hepatomegaly = st.radio("Гепатомегалия (Hepatomegaly)", ["N", "Y"], horizontal=True)
        spiders = st.radio("Сосудистые звёздочки (Spiders)", ["N", "Y"], horizontal=True)

    with col3:
        st.subheader("Лабораторные анализы")
        bilirubin = st.number_input("Билирубин (мг/дл)", min_value=1.0, value=2.4, step=0.1)
        albumin = st.number_input("Альбумин (г/дл)", min_value=1.0, value=3.3, step=0.1)
        prothrombin = st.number_input("Протромбиновое время (сек)", min_value=1.0, value=11.2, step=0.1)
        copper = st.number_input("Медь в моче (мкг/сут)", min_value=0, value=95, step=5)
        platelets = st.number_input("Тромбоциты (тыс./мкл)", min_value=1, value=210, step=10)
        sgot = st.number_input("АСТ / SGOT (Ед/мл)", min_value=1.0, value=115.0, step=5.0)
        alk_phos = st.number_input("Щелочная фосфатаза (Ед/л)", min_value=1.0, value=1200.0, step=50.0)
        cholesterol = st.number_input("Холестерин (мг/дл)", min_value=1, value=280, step=10)
        tryglicerides = st.number_input("Триглицериды (мг/дл)", min_value=1, value=110, step=10)

    submitted = st.form_submit_button("Рассчитать клинический риск", type="primary", use_container_width=True)

if submitted:
    payload = {
        "Drug": drug,
        "Age": int(age_years * 365),
        "Sex": sex,
        "Ascites": ascites,
        "Hepatomegaly": hepatomegaly,
        "Spiders": spiders,
        "Edema": edema,
        "Bilirubin": bilirubin,
        "Cholesterol": int(cholesterol),
        "Albumin": albumin,
        "Copper": int(copper),
        "Alk_Phos": alk_phos,
        "SGOT": sgot,
        "Tryglicerides": int(tryglicerides),
        "Platelets": int(platelets),
        "Prothrombin": prothrombin,
        "Stage": stage,
    }

    try:
        resp = requests.post(API_URL, json=payload, timeout=5)
        resp.raise_for_status()
        res = resp.json()

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Вероятность риска (D)", f"{res['risk_probability']:.1%}")
        m2.metric("Рабочий порог (F2)", f"{res['threshold_f2']:.1%}")
        m3.metric("Индекс Мейо (Mayo)", f"{res['mayo_score']:.2f}")
        m4.metric("Шкала ALBI", f"{res['albi_score']:.2f}")

        if res["high_risk_alert"]:
            st.error(f"🚨 {res['clinical_recommendation']}")
        else:
            st.success(f"✅ {res['clinical_recommendation']}")

        st.subheader("Индивидуальные факторы риска (SHAP-анализ)")
        shap_series = pd.Series(res["shap_contributions"])
        top_shap = shap_series.reindex(shap_series.abs().sort_values(ascending=True).tail(10).index)
        shap_vals = top_shap.to_numpy(dtype=float)
        shap_names = top_shap.index.tolist()

        fig, ax = plt.subplots(figsize=(9, 4))
        colors = ["#d95f5f" if v > 0 else "#2b5c8f" for v in shap_vals]
        ax.barh(shap_names, shap_vals, color=colors, height=0.65)
        ax.axvline(0, color="black", lw=0.9, linestyle="--")
        ax.set_xlabel("Вклад в логарифм шансов риска (красный — повышает риск, синий — снижает)")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

    except requests.exceptions.RequestException as err:
        st.warning(f"Не удалось связаться с API ({API_URL}). Проверьте запуск сервера. Ошибка: {err}")
