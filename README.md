Week 4: Predictive Modeling and Optimization in Logistics

This project focuses on building a machine learning model to predict logistics delivery time and identify potential high-risk shipments. A simulated logistics dataset was used to train and evaluate multiple regression models based on factors such as shipment distance, transportation mode, shipment volume, transportation cost, and other operational variables.

The project includes data preparation, feature selection, model training, testing, performance comparison, and feature importance analysis. Different models were evaluated using MAE, RMSE, and R-squared metrics to select the best-performing model.

The predictive results were then used to classify shipments into low, medium, and high-risk categories. Optimization strategies were proposed to improve delivery planning, resource allocation, transport selection, and monitoring of high-risk shipments.

Project Structure
week4-logistics-predictive-modeling/
│
├── data/
│   └── week4_logistics_dataset.csv
│
├── models/
│   └── best_delivery_time_model.pkl
│
├── outputs/
│   ├── model_performance_comparison.csv
│   ├── cross_validation_results.csv
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── shipment_risk_categories.csv
│   ├── shipment_risk_category.png
│   ├── predicted_logistics_data.csv
│   └── week4_project_summary.csv
│
├── report/
│   └── Week_4_Predictive_Modeling_and_Optimization_Report.docx
│
├── logistics_week4_prediction.py
└── README.md
Key Results
Best predictive feature: Shipment distance
High-risk shipments identified: 349
Average predicted delivery time was analyzed across risk categories
Optimization recommendations were developed based on predicted delivery risk
Technologies Used
Python
Pandas
NumPy
Scikit-learn
Matplotlib
Seaborn
Joblib
How to Run
pip install pandas numpy scikit-learn matplotlib seaborn joblib
python logistics_week4_prediction.py

This project demonstrates how predictive modeling can support proactive logistics decision-making and operational optimization.
