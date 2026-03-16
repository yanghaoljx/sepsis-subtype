import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.graph_objects as go
import os 
# --- 1. Page Configuration & Custom CSS ---
st.set_page_config(page_title="Sepsis Phenotype Predictor", page_icon="🧬", layout="wide")

# Inject custom CSS for a cleaner, academic "Nature-style" look
st.markdown("""
    <style>
    html, body, [class*="css"] {
        font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    }
    h1, h2, h3 {
        color: #111111;
        font-weight: 600;
    }
    .paper-title {
        font-family: "Georgia", serif;
        font-size: 2.5rem;
        font-weight: bold;
        color: #000000;
        border-bottom: 2px solid #e0e0e0;
        padding-bottom: 10px;
        margin-bottom: 20px;
    }
    .abstract-box {
        background-color: #f8f9fa;
        padding: 20px;
        border-left: 4px solid #003366;
        margin-bottom: 30px;
        font-size: 0.95rem;
        color: #333333;
        line-height: 1.6;
    }
    </style>
""", unsafe_allow_html=True)

# --- 2. Dictionaries & Definitions ---
FEATURE_MAP = {
    "年龄": "Age", "BMI": "BMI", "T": "Body Temp", "R": "RR", "舒张压": "DBP",
    "淋巴细胞绝对值": "ALC", "中性分叶核粒细胞绝对值": "ANC", "嗜酸细胞绝对值": "Eos#", 
    "嗜碱细胞绝对值": "Baso#", "晚幼红细胞": "Ortho-NRBC", "平均红细胞HGB浓度": "MCHC", 
    "平均红细胞HGB含量": "MCH", "细菌": "Bacteria(log10)", "纤维蛋白及纤维蛋白原降解产物": "FDPs", 
    "凝血酶时间": "TT", "二氧化碳分压": "PaCO2", "氧合血红蛋白浓度": "OxyHb",
    "高铁血红蛋白": "MetHb", "酸碱度": "pH", "阴离子间隙": "AG", "电导率": "Cond", 
    "镁": "Mg2+", "估算肾小球滤过率": "eGFR", "葡萄糖": "Glu", "白蛋白": "Alb",
    "球蛋白": "Glob", "总胆红素": "TBil", "谷氨酰转肽酶": "GGT", "AST/ALT": "AST/ALT Ratio",
    "肌钙蛋白-T": "hs-cTnT(log10)", "肌酸激酶同功酶MB质量": "CK-MB Mass", "降钙素原": "PCT"
}

def translate_feature(feat):
    """Fallback to original or title case if not in map"""
    return FEATURE_MAP.get(feat, feat.replace("_", " ").title())

# --- 3. Dictionaries & Definitions ---
cluster_name_mapping = {
    0: "Resilient Phenotype",
    1: "Storm Phenotype",
    2: "Smoldering Phenotype"
}

color_map = {
    "Resilient Phenotype": "#2ca02c", # Green
    "Storm Phenotype": "#d62728",     # Red
    "Smoldering Phenotype": "#ff7f0e" # Orange
}

phenotype_descriptions = {
    "Storm Phenotype": (
        "Characterized by a hyper-inflammatory state, severe vasoplegia, and rapid progression "
        "to multi-organ failure. Requires immediate and aggressive hemodynamic support."
    ),
    "Resilient Phenotype": (
        "Exhibits a balanced immunomodulatory response with stable physiological parameters. "
        "Associated with rapid lactate clearance and favorable 28-day survival rates."
    ),
    "Smoldering Phenotype": (
        "Defined by persistent low-grade inflammation, sustained mild organ dysfunction, "
        "and immunoparalysis. Correlates strongly with prolonged ICU length of stay."
    )
}

# --- 3. Load Model Artifacts (Strictly using your logic) ---
@st.cache_resource
def load_artifacts():
    # 假设你的文件路径正确
    artifacts = joblib.load("./results_final/best_gmm_clustering_pipeline.pkl")
    return artifacts

try:
    artifacts = load_artifacts()
    # 【修改点 1】保留原始特征名，模型只认这个
    original_features = artifacts['features']  
    imputer = artifacts['imputer']
    scaler = artifacts['scaler']
    gmm = artifacts['gmm_model']
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# 定义映射字典（保持原样）
FEATURE_MAP = {
    "年龄": "Age", "BMI": "BMI", "T": "Body Temp", "R": "RR", "舒张压": "DBP",
    "淋巴细胞绝对值": "ALC", "中性分叶核粒细胞绝对值": "ANC", "嗜酸细胞绝对值": "Eos#", 
    "嗜碱细胞绝对值": "Baso#", "晚幼红细胞": "Ortho-NRBC", "平均红细胞HGB浓度": "MCHC", 
    "平均红细胞HGB含量": "MCH", "细菌": "Bacteria(log10)", "纤维蛋白及纤维蛋白原降解产物": "FDPs", 
    "凝血酶时间": "TT", "二氧化碳分压": "PaCO2", "氧合血红蛋白浓度": "OxyHb",
    "高铁血红蛋白": "MetHb", "酸碱度": "pH", "阴离子间隙": "AG", "电导率": "Cond", 
    "镁": "Mg2+", "估算肾小球滤过率": "eGFR", "葡萄糖": "Glu", "白蛋白": "Alb",
    "球蛋白": "Glob", "总胆红素": "TBil", "谷氨酰转肽酶": "GGT", "AST/ALT": "AST/ALT Ratio",
    "肌钙蛋白-T": "hs-cTnT(log10)", "肌酸激酶同功酶MB质量": "CK-MB Mass", "降钙素原": "PCT"
}

import streamlit as st

# 这里的 URL 是一张关于医疗数据/实验室氛围的深色背景图
bg_img_url = "https://images.unsplash.com/photo-1576086213369-97a306d36557?auto=format&fit=crop&q=80&w=2000"

st.markdown(
    f"""
    <style>
    .hero-container {{
        height: 200px;
        background-image: linear-gradient(rgba(0, 51, 102, 0.7), rgba(0, 51, 102, 0.7)), url("{bg_img_url}");
        background-size: cover;
        background-position: center;
        border-radius: 10px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 20px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }}
    
    .paper-title {{
        color: white;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        font-size: 28px;
        font-weight: 700;
        text-align: center;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
        line-height: 1.2;
    }}
    </style>
    
    <div class="hero-container">
        <div class="paper-title">
            Clinical Phenotyping of Sepsis via Unsupervised Gaussian Mixture Modeling
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
st.markdown('<div class="authors">Translational Medicine & AI Laboratory · Department of Critical Care Medicine and Institutes for Systems Genetics</div>', unsafe_allow_html=True)


# --- 5. Tabbed Interface ---
tab_bg, tab_clinical, tab_methodology = st.tabs([
    "📖 Clinical Background", 
    "📊 Clinical Inference Engine", 
    "🔬 Methodology & Architecture"
])

# TAB 1: Background
with tab_bg:
    st.markdown("### The Challenge of Sepsis Heterogeneity")
    st.write(
        "Historically, sepsis has been treated as a monolithic condition using a 'one-size-fits-all' approach "
        "(e.g., standardized fluid resuscitation and broad-spectrum antibiotics). However, numerous randomized "
        "controlled trials (RCTs) have failed to show consistent survival benefits across all patient populations."
    )
    
    
    st.markdown("### Why Phenotyping Matters")
    st.write(
        "Recent advances in machine learning have revealed that sepsis comprises distinct biological and clinical "
        "sub-phenotypes. Identifying whether a patient is in a hyper-inflammatory 'Storm' state or a chronic 'Smoldering' "
        "trajectory allows for precise, personalized medicine—optimizing resource allocation in the ICU and potentially "
        "improving patient outcomes."
    )

# TAB 2: Inference Engine (Your full feature input)
with tab_clinical:
    st.markdown("### Patient Clinical Data Entry")
    
    with st.form("clinical_data_form", border=True):
        cols = st.columns(4)
        user_inputs = {}

        # 【修改点 2】遍历原始特征名
        for i, orig_feat in enumerate(original_features):
            # 获取对应的英文展示名
            display_name = FEATURE_MAP.get(orig_feat, orig_feat)
            
            with cols[i % 4]:
                # 根据原始名称或英文名称判断类型，设置默认值
                if orig_feat in ["年龄", "Age"]:
                    val = st.number_input(f"{display_name} (yr)", min_value=0.0, max_value=120.0, value=60.0)
                elif orig_feat in ["T", "Temp"]:
                    val = st.number_input(f"{display_name} (°C)", min_value=30.0, max_value=45.0, value=37.0)
                elif orig_feat == "酸碱度":
                    val = st.number_input(f"{display_name}", min_value=6.0, max_value=8.0, value=7.4)
                else:
                    val = st.number_input(f"{display_name}", value=0.0)

                # 重要：字典的 KEY 必须是 orig_feat (中文名)
                user_inputs[orig_feat] = val

        submit_button = st.form_submit_button(label="Execute GMM Prediction Inference", type="primary")

    if submit_button:
        # 【修改点 3】创建 DataFrame，此时列名已经是中文/原始名了
        input_df = pd.DataFrame([user_inputs])
        
        # 严格按照训练时的特征顺序重排
        input_df = input_df[original_features] 

        try:
            # 现在 input_df 的列名与模型 fit 时完全一致，不会报错
            imputed_data = imputer.transform(input_df)
            scaled_data = scaler.transform(imputed_data)

            cluster_idx = gmm.predict(scaled_data)[0]
            probs = gmm.predict_proba(scaled_data)[0]

            phenotype = cluster_name_mapping[cluster_idx]
            primary_color = color_map[phenotype]

            st.divider()
            st.markdown("### Computational Inference Results")

            col_res1, col_res2 = st.columns([1.5, 2])

            with col_res1:
                st.markdown(f"#### Primary Classification")
                st.markdown(
                    f"""
                    <div style="padding: 20px; border-radius: 5px; background-color: {primary_color}15; border-left: 5px solid {primary_color};">
                        <h2 style="margin:0; color: {primary_color};">{phenotype}</h2>
                    </div>
                    """, unsafe_allow_html=True
                )
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(f"**Clinical Signature:**<br> {phenotype_descriptions.get(phenotype, '')}", unsafe_allow_html=True)

            with col_res2:
                st.markdown(f"#### Posterior Probability Distribution")
                prob_df = pd.DataFrame({
                    'Phenotype': [cluster_name_mapping[i] for i in range(len(probs))],
                    'Probability': probs
                })

                fig = go.Figure(data=[go.Bar(
                    x=prob_df['Probability'],
                    y=prob_df['Phenotype'],
                    orientation='h',
                    marker_color=[color_map[p] for p in prob_df['Phenotype']],
                    text=[f"{p*100:.1f}%" for p in prob_df['Probability']],
                    textposition='auto'
                )])

                fig.update_layout(
                    xaxis_title="Posterior Probability",
                    yaxis_title="",
                    xaxis=dict(range=[0, 1]),
                    template="simple_white",
                    margin=dict(l=0, r=0, t=30, b=0),
                    height=250,
                    font=dict(family="Arial, sans-serif", size=12, color="#333")
                )
                st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"Inference execution failed. Please check input data compatibility: {e}")

# TAB 3: Methodology
with tab_methodology:
    st.markdown("### Algorithmic Architecture")
    
    st.markdown("#### Gaussian Mixture Model (GMM)")
    st.write("Patient phenotypes were identified using an unsupervised Gaussian Mixture Model. The probability density function is defined as:")
    
    st.latex(r"$$P(X) = \sum_{k=1}^{K} \pi_k \mathcal{N}(X | \mu_k, \Sigma_k)$$")
    
    st.write(
        "Where $K=3$ represents the predefined distinct clinical states. The optimization was achieved via the "
        "Expectation-Maximization (EM) algorithm to maximize the log-likelihood of the observed patient cohort data. "
        "Missing data was handled using iterative imputation, and features were standardized prior to clustering."
    )
    

# --- 6. Footer ---
st.markdown("---")
st.caption(
    "**Disclaimer:** This computational tool is intended for research purposes and retrospective data analysis only. "
    "It is not a medical device and should not supersede expert clinical judgment or institutional protocols."
)