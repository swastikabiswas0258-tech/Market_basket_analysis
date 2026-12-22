import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules
import time
data = pd.read_csv("merged_data.csv")
# Build one basket (list of purchased products) per transaction.
items = data.groupby('transaction_id')['name'].apply(
    lambda names: [str(name) for name in names if pd.notna(name)]
)

te = TransactionEncoder()  # convert the transactions into basket format
encoded_data = te.fit(items).transform(items)
basket = pd.DataFrame(encoded_data, columns=te.columns_)

#print(basket)


# apply fpgrowth 
frequent_itemsets = fpgrowth(basket, min_support =0.01, use_colnames=True)
#print(frequent_itemsets)
frequent_itemsets = fpgrowth(basket, min_support =0.05, use_colnames=True)
#print(frequent_itemsets)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.1)
#print(rules[['antecedents', 'consequents', 'support', 'confidence','lift']])

# compare execution time
start_time = time.time()
frequent_itemsets = fpgrowth(basket, min_support= 0.4,use_colnames= True)
end_time = time.time()
print("Execution time for FPGrowth:", end_time - start_time)#Execution time for FPGrowth: 0.0013093948364257812