import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt
import networkx as nx
from mlxtend.preprocessing import TransactionEncoder
import time

product= pd.read_csv("product.csv")
transactions = pd.read_csv("transactions.csv")
transaction_items = pd.read_csv("transaction_items.csv")
food_transactions = transactions[transactions['status'] == 'completed']
#print(food_transactions.head())

# Select training transactions
transactions = transactions[
    transactions['split'] == 'train'
]

#print("Training Transactions:",len(transactions))

#merging three files
merged_data = pd.merge(
    transaction_items,
    transactions,
    on='transaction_id'
)
merged_data = pd.merge(
    merged_data,
    product,
    on='product_id'
)
#print(merged_data.head())
merged_data = merged_data[merged_data['status'] == 'completed']
#print(merged_data.shape[0])
merged_data.to_csv("merged_data.csv", index=False)

#print(len(merged_data))


# Load merged dataset
df = pd.read_csv("merged_data.csv")

# Check dataset
#print(df.head())
#print(df.columns.tolist())

# Check rows and columns
#print(df.shape)

# Check missing values
#print(df.isnull().sum())

# Check duplicate values
#print(df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Check dataset information
#print(df.info())

popular_products = (
    df.groupby("name")["product_id"]
    .count()
    .sort_values(ascending=False)
    .head(10)
)

#print(popular_products)
#name
# Sauce            35
# Keyboard         28
# Filter papers    25
# Desk mat         22
# Pen              22
# Tea              20
# Coffee           20
# Mouse            18
# Rice             18
# Pasta            18
# Build one basket (list of purchased products) per transaction.
items = df.groupby('transaction_id')['name'].apply(
    lambda names: [str(name) for name in names if pd.notna(name)]
)

te = TransactionEncoder()  # convert the transactions into basket format
encoded_data = te.fit(items).transform(items)
basket = pd.DataFrame(encoded_data, columns=te.columns_)

#print(basket)
frequent_itemssets = apriori(basket, min_support=0.01, use_colnames = True ) # find frequent itemset
#print(frequent_itemssets)
frequent_itemssets = apriori(basket, min_support=0.05, use_colnames = True ) # find frequent itemset
#print(frequent_itemssets)

rules = association_rules(frequent_itemssets, metric="confidence", min_threshold=0.1)
#print(rules[['antecedents', 'consequents', 'support', 'confidence','lift']])

#high lift rules
high_lift_rules = rules[(rules['lift'] > 1.2) & (rules['confidence'] > 0.6)]
filtered_rules = high_lift_rules
print("high lift rules:", high_lift_rules)

# # compare execution time


start_time = time.time()
frequent_itemssets = apriori(basket, min_support=0.4, use_colnames = True )
end_time = time.time()
#print("Execution time for Apriori:", end_time - start_time) #Execution time for Apriori: 0.0017094612121582031 

# Create a directed graph
G = nx.DiGraph()

# Calculate product popularity
product_popularity = basket.sum()

# Add nodes (Products)
for product, popularity in product_popularity.items():
    G.add_node(product, popularity=popularity)

# Add edges using association rules
for _, row in filtered_rules.iterrows():

    for antecedent in row["antecedents"]:
        for consequent in row["consequents"]:

            G.add_edge(
                antecedent,
                consequent,
                weight=float(row["lift"])
            )

# Node sizes based on popularity
node_sizes = [
    G.nodes[node]["popularity"] * 100
    for node in G.nodes()
]

# Edge widths based on Lift
edge_widths = [
    G[u][v]["weight"] * 0.5
    for u, v in G.edges()
]

# Graph layout
pos = nx.spring_layout(G, seed=42)

# Draw network
plt.figure(figsize=(12, 8))


# Step 9: Draw improved network graph

plt.figure(figsize=(18, 12))

# Increase spacing between nodes
pos = nx.spring_layout(
    G,
    k=1.5,
    iterations=100,
    seed=42
)

nx.draw_networkx_nodes(
    G,
    pos,
    node_size=node_sizes,
    node_color="skyblue",
    edgecolors="black",
    linewidths=0.8
)

nx.draw_networkx_edges(
    G,
    pos,
    width=edge_widths,
    arrows=True,
    arrowsize=15,
    edge_color="gray",
    connectionstyle="arc3,rad=0.15"
)

nx.draw_networkx_labels(
    G,
    pos,
    font_size=9,
    font_weight="bold"
)

edge_labels = {
    (u, v): round(G[u][v]["weight"], 2)
    for u, v in G.edges()
}

nx.draw_networkx_edge_labels(
    G,
    pos,
    edge_labels=edge_labels,
    font_size=8,
    label_pos=0.5
)

plt.title(
    "Market Basket Analysis - Product Network",
    fontsize=16
)

plt.axis("off")
plt.tight_layout()

plt.savefig(
    "improved_network_visualization.png",
    dpi=300,
    bbox_inches="tight"
)

#plt.show()
print(filtered_rules[
    ["antecedents", "consequents", "support",
     "confidence", "lift"]
])
