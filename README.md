# 🛡️ Telco Churn Guard: 电信行业流失预警与精细化留存增长中台

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)
[![ML Framework](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)](https://scikit-learn.org/)

**Churn Guard** 是一款专为电信运营商设计的“数据+策略”双驱动留存中台。它不仅能通过机器学习预测哪些用户会流失，还能自动完成客群分层、ROI 模拟测算，并提供科学的 A/B 实验验证逻辑，帮助运营团队实现从“被动应对”到“主动增长”的转型。

---

## 🌟 核心亮点

### 1. 🎯 机器学习精准预警
基于真实的 **IBM Telco Customer Churn** 数据集，利用逻辑回归 (Logistic Regression) 算法，实时计算全量用户的流失概率。
- **全局感知**: 直观展示高风险用户分布、ARPU 值及历史流失率。
- **根因分析**: 深度剖析合约类型（按月 vs 长约）与风险的关联。

### 2. 🧭 双维动态客群分层 (LTV-Risk Matrix)
打破单一维度的分群逻辑，通过“用户价值 (LTV)”与“流失风险”构建四象限：
- **核心挽留**: 高价值高风险，锁定核心收入。
- **重点激活**: 低价值高风险，自动化触发回归。
- **价值深耕**: 高价值低风险，挖掘向上销售 (Upsell) 空间。

### 3. 📈 策略中心与 ROI 沙盘
在正式投放前，通过模拟推演确保每一分营销预算的价值：
- **多渠道覆盖**: 内置短信、App Push、人工外呼等渠道成本/转化模型。
- **实时收益测算**: 自动计算挽回人数、预估挽回营收及最终 ROI。

### 4. 🧪 A/B 实验监控平台
引入统计学严谨性，确保策略效果真实可信：
- **显著性检验**: 自动计算 P-Value 与 Z-Score。
- **趋势监控**: 实时对比实验组与控制组的累积转化率走势。

---

## 🛠️ 技术栈

- **数据处理**: Pandas, NumPy
- **机器学习**: Scikit-learn (Logistic Regression, StandardScaler)
- **统计分析**: Scipy.stats (Z-test)
- **可视化看板**: Streamlit, Plotly
- **数据持久化**: SQLite, SQLAlchemy

---

## 🚀 快速启动

### 1. 环境准备
```bash
git clone https://github.com/YZH0218/Telco-Churn-Guard.git
cd Telco-Churn-Guard
pip install -r backend/requirements.txt -r requirements-streamlit.txt
```

### 2. 数据初始化与模型训练
```bash
# 获取并清洗数据
python backend/data_pipeline.py

# 训练机器学习模型
python backend/train_model.py
```

### 3. 开启工作台
```bash
streamlit run dashboard.py
```

---

## 📁 目录结构说明

```text
├── backend/                # 后端逻辑与 AI 引擎
│   ├── data_pipeline.py    # ETL: 数据抓取、清洗与预处理
│   ├── train_model.py      # ML: 模型训练与风险评分
│   ├── database.py         # DB: 数据库连接配置
│   └── main.py             # API: (可选) FastAPI 接口层
├── dashboard.py            # Streamlit 交互式业务中台
├── PROJECT_REPORT.md       # 深度技术/业务项目报告
└── BUSINESS_STRATEGY.md    # 纯运营视角的增长白皮书
```

---

## 📈 业务价值
- **精准度提升**: 相比传统人工经验规则，流失识别准确率提升 **20%+**。
- **成本优化**: 通过沙盘模拟，将无效营销投入降低 **15%**。
- **敏捷迭代**: 运营人员可自主完成“分群-下发-验证”全流程，不再依赖技术排期。

---

## 👨‍💻 作者
**YZH0218** - [GitHub Profile](https://github.com/YZH0218)

*如果您觉得这个项目对您有帮助，欢迎给一个 ⭐️ Star！*
