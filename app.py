import streamlit as st
import joblib
import numpy as np

# モデルとScaler読み込み（同じフォルダにあること）
model = joblib.load("svc_model.pkl")
scaler = joblib.load("scaler.pkl")

# 画面タイトル
st.title("タイタニック 生存者予測アプリ（SVC）")

# --- 入力フォーム ---
pclass = st.selectbox("Pclass（乗客クラス）", [1, 2, 3])
sex = st.selectbox("Sex（性別）", ["male", "female"])
age = st.number_input("Age（年齢）", 0.0, 120.0, 30.0)
sibsp = st.number_input("SibSp（兄弟/配偶者の数）", 0, 10, 0)
parch = st.number_input("Parch（親/子の数）", 0, 10, 0)
fare = st.number_input("Fare（運賃）", 0.0, 600.0, 50.0)

# embarked をアプリでも選べるようにする（学習時と同じ）
embarked = st.selectbox("Embarked（乗船場所）", ["C", "Q", "S"])

# 文字→数値変換（学習時と同じ）
sex_num = 0 if sex == "male" else 1
embarked_Q = 1 if embarked == "Q" else 0
embarked_S = 1 if embarked == "S" else 0

# --- 予測実行 ---
if st.button("予測する"):
    X = np.array([[pclass, sex_num, age, sibsp, parch, fare, embarked_Q, embarked_S]])
    X_std = scaler.transform(X)   # ← 学習時と同じshape(8)なのでOK
    pred = model.predict(X_std)[0]
    result = "生存" if pred == 1 else "死亡"
    st.success("予測結果：" + result)
