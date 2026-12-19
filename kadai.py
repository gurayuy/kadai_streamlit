# 必要なライブラリをインポート
import streamlit as st
import numpy as np
import pandas as pd
import pickle
# 1. 保存されたモデルを読み込む
# 'rb'は読み込みモードを意味します（binary read mode）
with open('models/model_kadai.pkl', 'rb') as f:
    reg = pickle.load(f)
# 2. サイドバーにスライダーを作成してユーザーから入力を受け取る
st.sidebar.header('Input Features')

# ユーザーがスライダーで花の特徴を入力
sleep_hours = st.sidebar.slider('睡眠時間 (時間)', min_value=0.0, max_value=12.0, value=7.0, step=0.1)
screen_min = st.sidebar.slider('寝る前の画面時間 (分)', min_value=0, max_value=240, value=30, step=5)
caffeine = st.sidebar.slider('カフェイン摂取量 (mg/日)*コーヒー1杯当たり約90mg', min_value=0, max_value=600, value=200, step=10)
age = st.sidebar.slider('年齢', min_value=18, max_value=80, value=30, step=1)

# 3. メインパネルに入力された値を表示
st.title('日中疲労度予測')
st.write('## Input Value')

# 4. 入力値を DataFrame に変換(列名と並び順は、学習時の feature_cols と同じにする)
value_df = pd.DataFrame(
    [[sleep_hours, screen_min, caffeine, age]],
    columns=['sleep_hours', 'screen_min_before_bed', 'caffeine_mg_day', 'age'],
)

# 5. 入力された値を表示
st.write(value_df)

# 6. 予測(0〜100 の範囲に収める??)
pred = float(np.clip(reg.predict(value_df)[0], 0, 100))

# 6. 予測結果を表示
st.write('## Prediction')
st.write(f'予測される日中の疲労度スコアは {pred:.1f} 点(0〜100)です。平均は38点です。')
st.caption('テストデータでの平均誤差(MAE)は、約8.6点でした。')

print (type(reg))
print (type(reg).__module__)