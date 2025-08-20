import pandas as pd  
import os
from xgboost import XGBClassifier 
import pickle
import shap
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

file_path = 'E:/临床研究总结-钟文婷/临床研究总结-钟文婷/机器学习'  
csv_path = os.path.join(file_path, 'data1.csv')  # 导入os模块  
df = pd.read_csv(csv_path)



# 特征变量提取及转换
x=df[["postpartum_flare","postpartum_therapy","ALT_baseline","HBVDNA_before_delivery","HBsAg_before_delivery"]]

# 分类变量提取 
y=df["result"]
  
# 初始化XGB分类器  
# 设置参数：  

xgb = XGBClassifier(
    n_estimators=None,          # 同随机森林的树数量
    max_depth=1,
    colsample_bytree=None,
    min_child_weight=6,
    reg_lambda=1,
    subsample=None,
    learning_rate=0.35,        # XGBoost特有参数（默认0.3），控制每棵树对最终结果的贡献
    objective='binary:logistic',  # 用于二分类
    random_state=42)
  
# 训练模型  
xgb=xgb.fit(x, y)  
  
# 保存模型为.pkl文件（实际上是joblib格式，但习惯上称为.pkl）
with open("xgb.pkl",'wb') as file:
    pickle.dump(xgb,file)


