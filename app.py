import streamlit as st
import joblib
import numpy as np

# タイトル表示
st.title("タイタニック生存予測アプリ（SVC）")

# モデル読み込み（同じフォルダに置いたもの）
model = joblib.load("svc_model.pkl")
scaler = joblib.load("scaler.pkl")

# 入力フォーム
pclass = st.selectbox("Pclass（乗客クラス）", [1, 2, 3])
sex = st.selectbox("Sex（性別）", ["male", "female"])
age = st.number_input("Age（年齢）", 0, 120, 30)
sibsp = st.number_input("SibSp（兄弟/配偶者の数）", 0, 10, 0)
parch = st.number_input("Parch（親/子の数）", 0, 10, 0)
fare = st.number_input("Fare（運賃）", 0.0, 600.0, 50.0)

# 性別を数値に変換（学習時と同じ）
sex_num = 0 if sex == "male" else 1

# 予測ボタン
if st.button("予測する"):
    X = np.array([[pclass, sex_num, age, sibsp, parch, fare]])
    X_std = scaler.transform(X)
    pred = model.predict(X_std)[0]
    result = "生存" if pred == 1 else "死亡"
    st.success("予測結果：" + result)
