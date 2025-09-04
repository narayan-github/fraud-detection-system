# IEEE-CIS Fraud Detection System

A production-ready machine learning system for detecting fraudulent online transactions using advanced feature engineering and gradient boosting.

## 🎯 Project Highlights

- **95.61% AUC Score** - Excellent fraud discrimination capability
- **84.3% Recall Rate** - Catches most fraudulent transactions  
- **Production Ready** - Complete pipeline with monitoring framework
- **590K+ Transactions** - Large-scale dataset with memory optimization

## 📊 Key Results

| Metric | Value | Business Impact |
|--------|-------|----------------|
| **AUC Score** | 95.61% | Excellent ranking ability |
| **Precision** | 31.3% | Manageable false positive rate |
| **Recall** | 84.3% | Catches 84% of fraud cases |
| **Dataset Size** | 590K transactions | Real-world scale |

## 🔍 Key Discoveries

1. **Email domains** are the strongest fraud predictor (18.96% fraud rate for high-risk domains)
2. **Peak fraud hours** occur between 6-10 AM (>10% fraud rate)
3. **Product category 'C'** has 6x higher fraud rate than baseline
4. **Credit cards** are 2.75x riskier than debit cards
5. **Identity collection bias** - transactions with identity info have 4x higher fraud rate

## 🛠️ Technical Approach

### Data Engineering
- **Memory optimization** - Reduced usage from 2.1GB to 787MB
- **Missing value handling** - Strategic imputation for 174 high-missing features
- **Feature selection** - Focused on 230 most predictive features from 434 total

### Feature Engineering
```python
# Time-based features (critical discovery)
df['hour'] = (df['TransactionDT'] % (24*3600)) / 3600
df['is_peak_fraud_hour'] = ((df['hour'] >= 6) & (df['hour'] <= 10))

# Risk-based encoding  
product_risk = {'C': 0.117, 'S': 0.059, 'H': 0.048, 'R': 0.038, 'W': 0.020}
df['product_risk_score'] = df['ProductCD'].map(product_risk)

# Amount features
df['TransactionAmt_log'] = np.log1p(df['TransactionAmt'])
```

### Model Architecture
- **Algorithm**: LightGBM with gradient boosting
- **Class imbalance handling**: scale_pos_weight = 27.58 for 3.5% fraud rate
- **Optimization**: AUC metric with early stopping
- **Validation**: Stratified train/test split maintaining fraud distribution

## 🚀 Business Impact

### Fraud Prevention
- **Prevents 84% of fraudulent transactions** before completion
- **Reduces manual review workload** through automated risk scoring
- **Real-time predictions** with <100ms latency capability

### Cost Savings
- **False positive management**: 31.3% precision minimizes customer friction
- **Scalable deployment**: Memory-optimized for high transaction volumes
- **Automated monitoring**: Reduces operational overhead

## 📈 Model Performance

### Threshold Optimization
| Threshold | Precision | Recall | Use Case |
|-----------|-----------|--------|----------|
| 0.1 | 7.7% | 97.7% | Maximum fraud capture |
| **0.5** | **31.3%** | **84.3%** | **Balanced (Recommended)** |
| 0.8 | 68.7% | 66.6% | High precision |
| 0.9 | 84.1% | 52.4% | Minimize false alarms |

### Feature Importance Top 5
1. **R_emaildomain** - Email domain analysis (dominant predictor)
2. **C14** - Anonymized counting feature
3. **V317** - Vesta engineered feature  
4. **card1** - Payment card identifier
5. **TransactionAmt** - Transaction amount

## 🔧 Technologies Used

- **Python** - Core development language
- **LightGBM** - Gradient boosting framework  
- **Pandas & NumPy** - Data manipulation and analysis
- **Scikit-learn** - Model evaluation and preprocessing
- **Matplotlib** - Data visualization

## 📋 Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Running the Project
1. **Data Setup**: Download IEEE-CIS dataset to `/data/` directory
2. **Execute Notebook**: Run `fraud_detection_notebook.ipynb` step by step
3. **Model Training**: Complete pipeline trains and validates model automatically
4. **Results**: View performance metrics and feature importance analysis

### Production Deployment
The notebook includes:
- Model serialization for production use
- Real-time prediction function
- Monitoring framework setup
- Threshold optimization for business needs

## 📊 Dataset Information

- **Source**: IEEE-CIS Fraud Detection Competition
- **Size**: 590,540 transactions across 182 days
- **Features**: 394 transaction + 41 identity features
- **Target**: Binary classification (3.5% fraud rate)
- **Challenge**: Highly imbalanced dataset with anonymized features

## 🏆 Key Achievements

✅ **Excellent Performance**: 95.61% AUC score  
✅ **Production Ready**: Complete deployment pipeline  
✅ **Memory Efficient**: Optimized for large-scale processing  
✅ **Feature Engineering**: Discovered critical time and email patterns  
✅ **Business Value**: Clear fraud prevention and cost reduction impact  

## 📞 Contact

Feel free to reach out for questions about the implementation, methodology, or potential improvements!

---
*This project demonstrates end-to-end machine learning development from data exploration to production-ready deployment, with a focus on real-world business impact.*