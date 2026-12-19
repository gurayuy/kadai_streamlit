# 必要なライブラリをインポート
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
import pickle

# 1. Irisデータセットをロード
iris = datasets.load_iris()

# 2. データをDataFrameに変換
# 'data'は花の特徴（がく片の長さ・幅、花びらの長さ・幅）、'target'は花の種類
features = pd.DataFrame(iris['data'], columns=iris['feature_names'])  # 花の特徴データ
target = iris['target']  # 花の種類

# 3. 学習データとテストデータに分割
x_train, x_test, t_train, t_test = train_test_split(features, target, test_size=0.3, random_state=0)

# 4. モデルを作成
# RandomForestClassifierは複数の決定木を使った分類アルゴリズム
model = RandomForestClassifier()

# 5. モデルにデータを与えて学習させる
model.fit(x_train, t_train)

# 6. モデルの評価
print('train score : ', model.score(x_train, t_train))
print('test score : ', model.score(x_test, t_test))

# 7. 学習したモデルをファイルに保存
# 'wb'は書き込みモードを意味します（binary write mode）
with open('models/model_iris.pkl', 'wb') as f:
    pickle.dump(model, f)
