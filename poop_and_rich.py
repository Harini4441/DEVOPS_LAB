import pandas as pd

# Create dataset classifying Poor and Rich based on Income and Savings
data = {
    'Income':,
    'Savings':,
    'Category': ['Poor', 'Poor', 'Poor', 'Rich', 'Rich', 'Rich', 'Poor', 'Rich']
}

df = pd.DataFrame(data)
df.to_csv('poor_and_rich_data.csv', index=False)

print("Dataset created successfully!")
print(df)
