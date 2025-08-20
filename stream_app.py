import streamlit as st
import pandas as pd
import pickle
import os
import shap
import numpy as np
import matplotlib.pyplot as plt  # 添加绘图库

# 设置页面标题
st.set_page_config(page_title="HBeAg预测模型", layout="wide")
st.header("HBeAg seroclearance after delivery predictor")

# 模型加载
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'xgb.pkl')
    try:
        with open(model_path, 'rb') as file:
            return pickle.load(file)
    except Exception as e:
        st.error(f"Model loading failed: {str(e)}")
        return None

model = load_model()

# 用户输入表单
with st.form("prediction_form"):
    postpartum_flare = st.selectbox("Select postpartum_flare", ("No", "Yes"))
    postpartum_therapy = st.selectbox('Select postpartum_therapy', 
                                   ("discontinue_treatment", "continue_treatment", 
                                    "discontinue but retreatment"))
    ALT_baseline = st.number_input("Enter ALT_baseline", min_value=0)
    HBVDNA_before_delivery = st.number_input("Enter HBVDNA_before_delivery", min_value=0)
    HBsAg_before_delivery = st.number_input("Enter HBsAg_before_delivery", min_value=0.0)
    
    submitted = st.form_submit_button("Predict")

if submitted and model is not None:
    # 数据转换
    postpartum_flare_num = 0 if postpartum_flare == "No" else 1
    therapy_mapping = {
        "discontinue_treatment": 0,
        "continue_treatment": 1,
        "discontinue but retreatment": 2
    }
    postpartum_therapy_num = therapy_mapping[postpartum_therapy]
    
    # 创建输入数据数组（重点修复）
    input_data = np.array([[postpartum_flare_num, postpartum_therapy_num, ALT_baseline, 
                          HBVDNA_before_delivery, HBsAg_before_delivery]], 
                          dtype=np.float32)
    
    # 预测方法优化
    try:
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(input_data)
            positive_prob = proba[0][1] if proba.ndim == 2 and proba.shape[1] > 1 else proba[0]
        else:
            prediction = model.predict(input_data)
            positive_prob = prediction[0] if prediction.ndim == 1 else prediction[0][1]
    except Exception as e:
        st.error(f"预测失败: {str(e)}")
        positive_prob = 0.5  # 安全默认值
    
    # 显示结果
    st.success(f"**Probability of positive outcome:** {positive_prob:.1%}")
    
    # SHAP解释部分修复（使用瀑布图）
    with st.spinner('Generating explanation...'):
        try:
            # 直接使用数值数组而不是DataFrame
            feature_names = ["postpartum_flare", "postpartum_therapy", "ALT_baseline",
                           "HBVDNA_before_delivery", "HBsAg_before_delivery"]
            
            # 创建SHAP解释器
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(input_data)
            
            # 处理不同格式的SHAP值
            if isinstance(shap_values, list):
                # 多分类情况
                shap_values = np.array(shap_values)[:, 0, :]  # 取第一个样本的所有类别
                base_value = explainer.expected_value[0] if isinstance(explainer.expected_value, list) else explainer.expected_value
            else:
                # 二分类或回归
                base_value = explainer.expected_value[0] if isinstance(explainer.expected_value, np.ndarray) else explainer.expected_value
            
            # 创建并显示瀑布图
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.plots.waterfall(
                shap.Explanation(
                    values=shap_values[0][1] if isinstance(shap_values, list) else shap_values[0],
                    base_values=base_value,
                    feature_names=feature_names
                ),
                max_display=10,
                show=False
            )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            
        except Exception as e:
            st.error(f"解释生成失败: {str(e)}")
            # 备用显示原始SHAP值
            if 'shap_values' in locals():
                st.write("SHAP Values:", shap_values)
                st.write("Expected Value:", explainer.expected_value)