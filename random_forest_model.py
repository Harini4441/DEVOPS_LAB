import os
import numpy as np
import pandas as pd

def generate_socioeconomic_data(num_samples=500, random_seed=42):
    """
    Generates a synthetic dataset classifying individuals into 'Poor' or 'Rich'
    based on multiple financial and demographic indicators.
    """
    np.random.seed(random_seed)
    print(f"Generating {num_samples} socioeconomic records...")

    # Demographic features
    ages = np.random.randint(21, 68, size=num_samples)
    education_years = np.random.choice([10, 12, 14, 16, 18, 20], size=num_samples, p=[0.15, 0.25, 0.15, 0.25, 0.15, 0.05])
    dependents = np.random.randint(0, 5, size=num_samples)

    # Financial features correlated with age and education
    base_income = (education_years * 4500) + (ages * 800) + np.random.normal(0, 18000, size=num_samples)
    annual_income = np.clip(base_income, 15000, 350000).round(2)

    # Expenses scale with income and number of dependents
    expense_ratio = np.random.uniform(0.35, 0.95, size=num_samples)
    monthly_expenses = ((annual_income / 12) * expense_ratio + (dependents * 300)).round(2)

    # Savings and Assets
    annual_surplus = np.maximum(0, annual_income - (monthly_expenses * 12))
    savings = (annual_surplus * np.random.uniform(0.5, 3.5, size=num_samples)).round(2)
    assets_value = (savings * np.random.uniform(1.2, 4.0, size=num_samples) + np.random.normal(10000, 15000, size=num_samples)).clip(0).round(2)
    debt = (annual_income * np.random.uniform(0.05, 0.85, size=num_samples)).round(2)

    # Create DataFrame
    df = pd.DataFrame({
        'Age': ages,
        'Education_Years': education_years,
        'Dependents': dependents,
        'Annual_Income': annual_income,
        'Monthly_Expenses': monthly_expenses,
        'Savings': savings,
        'Assets_Value': assets_value,
        'Debt': debt
    })

    # Calculate Net Worth and Savings-to-Income Ratio for labeling
    df['Net_Worth'] = (df['Savings'] + df['Assets_Value'] - df['Debt']).round(2)
    df['Savings_Ratio'] = (df['Savings'] / df['Annual_Income']).round(4)

    # Define Target Classification: 'Rich' vs 'Poor'
    # Criteria: Net Worth above 120,000 AND Annual Income above 85,000
    conditions = (df['Net_Worth'] > 120000) & (df['Annual_Income'] > 85000)
    df['Category'] = np.where(conditions, 'Rich', 'Poor')

    return df

def summarize_and_save(df, filename='poor_and_rich_data.csv'):
    """Prints summary statistics and exports the dataset to CSV."""
    print("\n--- Dataset Summary ---")
    print(f"Total Records: {len(df)}")
    print("\nClass Distribution:")
    print(df['Category'].value_counts())

    print("\nAverage Metrics by Category:")
    summary = df.groupby('Category')[['Annual_Income', 'Monthly_Expenses', 'Savings', 'Net_Worth']].mean().round(2)
    print(summary)

    df.to_csv(filename, index=False)
    print(f"\nDataset successfully saved to '{os.path.abspath(filename)}'")

if __name__ == "__main__":
    dataset = generate_socioeconomic_data(num_samples=500, random_seed=42)
    summarize_and_save(dataset, filename='poor_and_rich_data.csv')
