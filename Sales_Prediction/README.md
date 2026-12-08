# Sales Prediction Using Python

## Project Overview
This project predicts product sales based on advertising expenditure across TV, Radio, and Newspaper channels using **Multiple Linear Regression**.

## Dataset
The project uses the classic 200-observation Advertising dataset associated with the ISLR textbook and commonly distributed through Kaggle mirrors. It contains:
- `TV`: TV advertising budget
- `Radio`: Radio advertising budget
- `Newspaper`: Newspaper advertising budget
- `Sales`: Product sales (target)

The unused row-index column found in some copies of the source CSV is omitted. The dataset has 200 rows and 4 columns.

**Dataset reference:** [Advertising.csv dataset mirror](https://github.com/selva86/datasets/blob/master/Advertising.csv). The original textbook resource is [statlearning.com](https://www.statlearning.com/).

## Technologies Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook.

## Workflow
1. Load and inspect the dataset.
2. Check data types and missing values.
3. Perform exploratory data analysis and correlation analysis.
4. Visualize TV, Radio, and Newspaper against Sales.
5. Split the data into training and testing sets.
6. Train a Linear Regression model.
7. Generate predictions and evaluate using MAE, MSE, RMSE, and R².
8. Predict sales for a sample advertising budget.

## Model
**Algorithm:** Multiple Linear Regression  
**Features:** TV, Radio, Newspaper  
**Target:** Sales  
**Split:** 80% training and 20% testing, `random_state=42`.

The original project notes recorded an R² score of **0.9059** and coefficients approximately TV=0.0545, Radio=0.1009, Newspaper=0.0043, intercept=4.7141. The included notebook and script recalculate metrics from the bundled dataset and split, so their printed values are the reproducible results for this rebuilt version.

## Project Structure
```text
Sales_Prediction/
├── data/
│   └── advertising.csv
├── notebooks/
│   └── Sales_Prediction.ipynb
├── outputs/
│   ├── actual_vs_predicted.png
│   ├── correlation_heatmap.png
│   ├── newspaper_vs_sales.png
│   ├── radio_vs_sales.png
│   ├── tv_vs_sales.png
│   └── model_metrics.csv
├── src/
│   └── Sales_Prediction.py
├── requirements.txt
└── README.md
```

## How to Run
From the `Sales_Prediction` directory:

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\Scripts\activate      # Windows
pip install -r requirements.txt
python src/Sales_Prediction.py
```

To open the notebook:

```bash
jupyter notebook notebooks/Sales_Prediction.ipynb
```

## Conclusion
The project demonstrates a complete supervised-learning workflow for estimating sales from advertising budgets. In this dataset, TV and Radio show stronger positive relationships with Sales than Newspaper.
