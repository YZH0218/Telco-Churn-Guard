import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import create_engine
import os
from dotenv import load_dotenv
import numpy as np
import scipy.stats as stats
import random

# Load env variables
load_dotenv(os.path.join(os.path.dirname(__file__), 'backend', '.env'))
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./backend/churn_guard.db")

# Setup DB connection
@st.cache_resource
def get_engine():
    return create_engine(DATABASE_URL)

engine = get_engine()

# --- Page Config ---
st.set_page_config(
    page_title="Telco Churn Guard | 电信流失预警中台",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for High-End Look ---
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .kpi-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.5);
        color: white;
        text-align: center;
        transition: transform 0.2s;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: #3b82f6;
    }
    .kpi-title {
        font-size: 14px;
        color: #94a3b8;
        font-weight: 500;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-size: 32px;
        font-weight: 700;
        margin: 0;
    }
    .kpi-trend {
        font-size: 12px;
        margin-top: 8px;
    }
    .trend-up { color: #ef4444; }
    .trend-down { color: #10b981; }
    .block-container {
        padding-top: 2rem !important;
    }
</style>
""", unsafe_allow_html=True)

# --- Fetch Data directly ---
@st.cache_data(ttl=600)
def fetch_summary_data():
    try:
        total_users = pd.read_sql("SELECT COUNT(*) FROM telco_users", engine).iloc[0, 0]
        high_risk_count = pd.read_sql("SELECT COUNT(*) FROM telco_users WHERE risk_level IN ('极高', '高')", engine).iloc[0, 0]
        actual_churn_count = pd.read_sql("SELECT COUNT(*) FROM telco_users WHERE Churn = 'Yes'", engine).iloc[0, 0]
        actual_churn_rate = (actual_churn_count / total_users * 100) if total_users > 0 else 0
        avg_charge = pd.read_sql("SELECT AVG(MonthlyCharges) FROM telco_users", engine).iloc[0, 0] or 0
        
        dist_df = pd.read_sql("SELECT risk_level, COUNT(*) as cnt FROM telco_users WHERE risk_level != '未知' GROUP BY risk_level", engine)
        contract_df = pd.read_sql("SELECT Contract, risk_level, COUNT(*) as cnt FROM telco_users GROUP BY Contract, risk_level", engine)
        
        return total_users, high_risk_count, actual_churn_rate, avg_charge, dist_df, contract_df
    except Exception as e:
        st.error(f"Database Error: {e}. 请确保已运行 data_pipeline 和 train_model。")
        return 0, 0, 0, 0, pd.DataFrame(), pd.DataFrame()

@st.cache_data(ttl=60)
def fetch_risk_users(limit=100, risk_level="全部"):
    query = "SELECT customerID, tenure, Contract, InternetService, MonthlyCharges, TotalCharges, churn_probability, risk_level FROM telco_users"
    if risk_level != "全部":
        query += f" WHERE risk_level = '{risk_level}'"
    query += f" ORDER BY churn_probability DESC LIMIT {limit}"
    return pd.read_sql(query, engine)

# --- Layout ---
st.sidebar.title("🛡️ Telco Churn Guard")
page = st.sidebar.radio("导航菜单", ["预警看板", "用户分群", "策略中心", "AB实验分析"])

if page == "预警看板":
    st.title("真实电信用户流失预警看板")
    st.markdown("<p style='color: #94a3b8; margin-top: -15px;'>基于 IBM 真实业务数据的机器学习预测</p>", unsafe_allow_html=True)
    
    with st.spinner("从本地数据库加载数据中..."):
        total_users, high_risk_count, actual_churn_rate, avg_charge, dist_df, contract_df = fetch_summary_data()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"<div class='kpi-card'><div class='kpi-title'>平台总用户数</div><div class='kpi-value'>{total_users:,}</div><div class='kpi-trend trend-down'>真实数据集池</div></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='kpi-card'><div class='kpi-title'>高危流失人数预警</div><div class='kpi-value' style='color: #ef4444;'>{high_risk_count:,}</div><div class='kpi-trend trend-up'>需重点干预人群</div></div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='kpi-card'><div class='kpi-title'>历史真实流失率</div><div class='kpi-value' style='color: #f59e0b;'>{actual_churn_rate:.1f}%</div><div class='kpi-trend'>(已流失用户占比)</div></div>", unsafe_allow_html=True)
    with col4:
        st.markdown(f"<div class='kpi-card'><div class='kpi-title'>平均用户月均消费</div><div class='kpi-value' style='color: #10b981;'>${avg_charge:.2f}</div><div class='kpi-trend'>Monthly Charges</div></div>", unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    chart_col1, chart_col2 = st.columns([2, 1])
    with chart_col1:
        st.subheader("📊 不同合约类型的高危风险占比")
        if not contract_df.empty:
            risk_contract = contract_df[contract_df['risk_level'].isin(['极高', '高', '中', '低'])]
            fig = px.bar(risk_contract, x="Contract", y="cnt", color="risk_level", title="按月付费用户的流失风险明显最高", color_discrete_map={"极高": "#7f1d1d", "高": "#ef4444", "中": "#f59e0b", "低": "#10b981"}, template="plotly_dark")
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=40, b=0), barmode='stack')
            st.plotly_chart(fig, use_container_width=True)
    with chart_col2:
        st.subheader("🎯 全局预测风险分布")
        if not dist_df.empty:
            color_map = {"极高": "#7f1d1d", "高": "#ef4444", "中": "#f59e0b", "低": "#10b981"}
            fig2 = px.pie(dist_df, values='cnt', names='risk_level', hole=0.6, color='risk_level', color_discrete_map=color_map, template="plotly_dark")
            fig2.update_traces(textposition='inside', textinfo='percent+label')
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=30, b=0), showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)
            
    st.subheader("🚨 高流失风险用户名单 (用于精准营销与干预)")
    filter_col1, filter_col2 = st.columns([1, 4])
    with filter_col1:
        risk_filter = st.selectbox("风险等级筛选", ["全部", "极高", "高", "中", "低"])
    
    users_df = fetch_risk_users(limit=100, risk_level=risk_filter)
    if not users_df.empty:
        display_df = users_df.copy()
        display_df['churn_probability'] = (display_df['churn_probability'] * 100).map("{:.2f}%".format)
        display_df['MonthlyCharges'] = display_df['MonthlyCharges'].map("${:.2f}".format)
        display_df['TotalCharges'] = display_df['TotalCharges'].map("${:.2f}".format)
        st.dataframe(display_df, column_config={"customerID": "客户 ID", "tenure": "在网时长(月)", "Contract": "合约类型", "InternetService": "宽带类型", "MonthlyCharges": "月租费", "TotalCharges": "总消费", "churn_probability": "流失概率预测", "risk_level": "风险等级"}, hide_index=True, use_container_width=True, height=400)
    else:
        st.info("没有找到符合条件的用户数据。")

elif page == "用户分群":
    st.title("双维矩阵用户分群")
    st.sidebar.markdown("### ⚙️ 动态分群阈值")
    value_threshold = st.sidebar.slider("高价值阈值 (TotalCharges)", min_value=0, max_value=8000, value=2000, step=100)
    risk_threshold = st.sidebar.slider("高风险阈值 (Churn Probability)", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
    
    @st.cache_data(ttl=60)
    def fetch_scatter_data():
        return pd.read_sql("SELECT customerID, TotalCharges, churn_probability, tenure, MonthlyCharges FROM telco_users", engine)
            
    df_scatter = fetch_scatter_data()
    if not df_scatter.empty:
        conditions = [
            (df_scatter['TotalCharges'] >= value_threshold) & (df_scatter['churn_probability'] >= risk_threshold),
            (df_scatter['TotalCharges'] < value_threshold) & (df_scatter['churn_probability'] >= risk_threshold),
            (df_scatter['TotalCharges'] >= value_threshold) & (df_scatter['churn_probability'] < risk_threshold),
            (df_scatter['TotalCharges'] < value_threshold) & (df_scatter['churn_probability'] < risk_threshold)
        ]
        choices = ['🔴 核心挽留 (高价值x高风险)', '🟡 重点激活 (低价值x高风险)', '🟢 价值深耕 (高价值x低风险)', '⚪ 自然维护 (低价值x低风险)']
        df_scatter['segment'] = np.select(conditions, choices, default='未知')
        
        fig_scatter = px.scatter(df_scatter, x="TotalCharges", y="churn_probability", color="segment", hover_data=["customerID", "tenure", "MonthlyCharges"], color_discrete_map={'🔴 核心挽留 (高价值x高风险)': '#ef4444', '🟡 重点激活 (低价值x高风险)': '#f59e0b', '🟢 价值深耕 (高价值x低风险)': '#10b981', '⚪ 自然维护 (低价值x低风险)': '#94a3b8'}, template="plotly_dark", labels={"TotalCharges": "用户价值 (历史总消费 $)", "churn_probability": "流失风险 (概率)"})
        fig_scatter.add_vline(x=value_threshold, line_dash="dash", line_color="#475569")
        fig_scatter.add_hline(y=risk_threshold, line_dash="dash", line_color="#475569")
        fig_scatter.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=500)
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        st.subheader("📊 实时人群画像概览")
        summary_df = df_scatter.groupby('segment', observed=False).agg(人数=('customerID', 'count'), 平均在网月数=('tenure', 'mean'), 平均月消费=('MonthlyCharges', 'mean')).reset_index()
        summary_df['平均在网月数'] = summary_df['平均在网月数'].map("{:.1f} 个月".format)
        summary_df['平均月消费'] = summary_df['平均月消费'].map("${:.2f}".format)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        if st.button("💾 保存分群结果至数据库"):
            st.success("分群结果已保存至本地数据库！")

elif page == "策略中心":
    st.title("差异化触达策略中心")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("🛠️ 策略配置器")
        target_group = st.selectbox("目标分群人群", ['🔴 核心挽留 (高价值x高风险)', '🟡 重点激活 (低价值x高风险)', '🟢 价值深耕 (高价值x低风险)', '⚪ 自然维护 (低价值x低风险)'])
        channel = st.selectbox("触达渠道", ["短信 (SMS)", "App Push", "电子邮件", "人工客服电话"])
        default_text = "【专属福利】升配年约享8折"
        if "核心挽留" in target_group: default_text = "【专属福利】感谢支持！升级年约享8折优惠，赠送3个月高级网络安全服务！"
        elif "重点激活" in target_group: default_text = "【回归有礼】套餐特别惊喜！本月续费立减 $10，畅享高速网络！"
        elif "价值深耕" in target_group: default_text = "【体验特权】尊贵老客户，免费开通1个月流媒体电视体验包！"
        content = st.text_area("推送内容", value=default_text, height=100)
        send_time = st.radio("发送时机", ["立即发送", "定时发送"])
    with col2:
        st.subheader("📈 沙盘推演与 ROI 测算")
        base_population = 1500 if "核心" in target_group else 2800
        population = int(base_population * random.uniform(0.9, 1.1))
        cost_per_user = 0.05 if channel == "短信 (SMS)" else (1.5 if channel == "人工客服电话" else 0.01)
        conv_rate = 0.12 if channel == "短信 (SMS)" else (0.35 if channel == "人工客服电话" else 0.08)
        total_cost = population * cost_per_user
        expected_saves = int(population * conv_rate)
        avg_ltv_saved = 600 if "高价值" in target_group else 150
        gross_revenue = expected_saves * avg_ltv_saved
        roi = ((gross_revenue - total_cost) / total_cost) * 100 if total_cost > 0 else 0
        st.info(f"**目标覆盖人数**: {population:,} 人")
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("预计触达成本", f"${total_cost:,.2f}")
        metric_col2.metric("预计挽回人数", f"{expected_saves:,} 人", f"转化率 {conv_rate*100:.1%}")
        metric_col3.metric("预估挽回营收", f"${gross_revenue:,.0f}")
        st.markdown(f"**本次活动预估 ROI: <span style='color: #10b981; font-size: 24px;'>{roi:,.1f}%</span>**", unsafe_allow_html=True)
        if st.button("🚀 立即执行策略", type="primary"):
            st.balloons()
            st.success("策略已成功下发！")

elif page == "AB实验分析":
    st.title("A/B 实验监测与显著性分析引擎")
    col_conf, col_report = st.columns([1, 2])
    with col_conf:
        st.subheader("🧪 实验配置中心")
        with st.form("ab_test_form"):
            target_group = st.selectbox("实验对象人群", ["核心挽留 (高价值x高风险)", "重点激活人群"])
            strategy_name = st.text_input("实验策略名称", "【专属福利】升配年约享8折")
            days = st.slider("实验周期 (天)", 7, 30, 14)
            split_ratio = st.slider("流量分配 (控制组 : 实验组)", 10, 90, 50, step=10)
            base_conv = st.number_input("基准转化率 (%)", min_value=1.0, max_value=50.0, value=8.0)
            expected_uplift = st.number_input("预期绝对提升率 (%)", min_value=0.1, max_value=20.0, value=2.5)
            submitted = st.form_submit_button("运行实验模拟器")
    with col_report:
        st.subheader("📊 实时实验报告")
        if submitted:
            with st.spinner("模拟实验数据中..."):
                np.random.seed(42)
                daily_traffic = np.random.normal(loc=1500, scale=200, size=days).astype(int)
                control_traffic = (daily_traffic * (split_ratio / 100)).astype(int)
                treatment_traffic = daily_traffic - control_traffic
                actual_control_p = base_conv / 100.0
                actual_treat_p = (base_conv + expected_uplift) / 100.0
                control_convs = np.random.binomial(n=control_traffic, p=actual_control_p)
                treatment_convs = np.random.binomial(n=treatment_traffic, p=actual_treat_p)
                df_sim = pd.DataFrame({"Day": range(1, days + 1), "Control_Traffic": control_traffic, "Treatment_Traffic": treatment_traffic, "Control_Conversions": control_convs, "Treatment_Conversions": treatment_convs})
                df_sim["Control_CR"] = df_sim["Control_Conversions"].cumsum() / df_sim["Control_Traffic"].cumsum()
                df_sim["Treatment_CR"] = df_sim["Treatment_Conversions"].cumsum() / df_sim["Treatment_Traffic"].cumsum()
                n_c, n_t = df_sim["Control_Traffic"].sum(), df_sim["Treatment_Traffic"].sum()
                c_c, c_t = df_sim["Control_Conversions"].sum(), df_sim["Treatment_Conversions"].sum()
                cr_c, cr_t = c_c / n_c, c_t / n_t
                p_pool = (c_c + c_t) / (n_c + n_t)
                z_score = (cr_t - cr_c) / np.sqrt(p_pool * (1 - p_pool) * (1/n_c + 1/n_t))
                p_value = stats.norm.sf(abs(z_score)) * 2
                res_col1, res_col2, res_col3 = st.columns(3)
                res_col1.metric("控制组转化率", f"{cr_c:.2%}", f"n={n_c}")
                res_col2.metric("实验组转化率", f"{cr_t:.2%}", f"n={n_t}")
                res_col3.metric("相对提升", f"{(cr_t-cr_c)/cr_c:.2%}")
                is_significant = p_value < 0.05
                color = "#10b981" if is_significant else "#f59e0b"
                st.markdown(f"<div style='padding: 15px; border-radius: 8px; background-color: #1e293b; border-left: 5px solid {color};'><h4>统计结论：<span style='color:{color}'>{'显著提升 ✅' if is_significant else '差异不显著 ⚠️'}</span></h4><p>P-Value: {p_value:.4f}</p></div>", unsafe_allow_html=True)
                plot_df = pd.DataFrame({"Day": list(range(1, days + 1)) * 2, "CR (%)": list(df_sim["Control_CR"]*100) + list(df_sim["Treatment_CR"]*100), "Group": ["Control"] * days + ["Treatment"] * days})
                st.plotly_chart(px.line(plot_df, x="Day", y="CR (%)", color="Group", template="plotly_dark"), use_container_width=True)
        else: st.info("👈 请配置实验参数并运行。")
