import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1) Load dataset
df = pd.read_csv("imdb_movies.csv")


print("Columns in dataset:", list(df.columns))
print("Number of rows:", len(df))

# 2) Column mapping 

col_score  = "score"    
col_rev    = "revenue"   
col_budget = "budget_x"  
col_genre  = "genre"     
col_title  = "names"     

# 3) Basic cleaning


for c in [col_score, col_rev, col_budget]:
    df[c] = pd.to_numeric(df[c], errors="coerce")


df_clean = df.dropna(subset=[col_score]).copy()


df_rev = df_clean.dropna(subset=[col_rev]).copy()
df_rev = df_rev[df_rev[col_rev] > 0].copy()


df_bud = df_clean.dropna(subset=[col_budget, col_rev]).copy()
df_bud = df_bud[(df_bud[col_budget] > 0) & (df_bud[col_rev] > 0)].copy()


df_rev["log_revenue"] = np.log10(df_rev[col_rev])
df_bud["log_budget"]  = np.log10(df_bud[col_budget])
df_bud["log_revenue"] = np.log10(df_bud[col_rev])

print("\nAfter cleaning:")
print("Rows with score:", len(df_clean))
print("Rows with revenue > 0:", len(df_rev))
print("Rows with budget > 0 and revenue > 0:", len(df_bud))

# 4) Chart 1: Score vs Revenue (log y)

plt.figure(figsize=(10, 7))
plt.scatter(df_rev[col_score], df_rev[col_rev], alpha=0.35)
plt.yscale("log")
plt.title("Perceived quality vs Revenue (IMDb score vs revenue)")
plt.xlabel("IMDb score")

# 5) Chart 2: Budget vs Revenue (log-log)

plt.figure(figsize=(10, 7))
plt.scatter(df_bud[col_budget], df_bud[col_rev], alpha=0.35)
plt.xscale("log")
plt.yscale("log")
plt.title("Budget vs Revenue (log-log)")
plt.xlabel("Budget (log scale)")
plt.ylabel("Revenue (log scale)")
plt.tight_layout()
plt.show()

plt.ylabel("Revenue (log scale)")
plt.tight_layout()
plt.show()

# 6) Chart 3: Revenue by Genre (Top N) - boxplot on log10(revenue)

df_gen = df_rev.copy()


df_gen[col_genre] = df_gen[col_genre].astype(str)
df_gen["main_genre"] = (
    df_gen[col_genre]
    .str.replace("|", ",", regex=False)
    .str.split(",")
    .str[0]
    .str.strip()
)

top_n = 10
top_genres = df_gen["main_genre"].value_counts().head(top_n).index.tolist()

df_top = df_gen[df_gen["main_genre"].isin(top_genres)].copy()

data = [
    df_top.loc[df_top["main_genre"] == g, "log_revenue"].dropna().values
    for g in top_genres
]

plt.figure(figsize=(12, 7))
plt.boxplot(data, tick_labels=top_genres, showfliers=False)
plt.title(f"Revenue distribution by genre (Top {top_n} genres) - log10(revenue)")
plt.xlabel("Main genre")
plt.ylabel("log10(Revenue)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()

# 7) Chart 4: Outliers (Top K by revenue) with annotations

top_k = 10
df_out = df_rev.nlargest(top_k, col_rev).copy()

plt.figure(figsize=(10, 7))
plt.scatter(df_rev[col_score], df_rev[col_rev], alpha=0.25)
plt.yscale("log")
plt.title(f"Outliers: Top {top_k} movies by revenue (annotated)")
plt.xlabel("IMDb score")
plt.ylabel("Revenue (log scale)")


plt.scatter(df_out[col_score], df_out[col_rev], alpha=0.9)


for _, r in df_out.iterrows():
    name = str(r[col_title])[:25]
    plt.annotate(
        name,
        (r[col_score], r[col_rev]),
        textcoords="offset points",
        xytext=(5, 5),
        fontsize=8
    )

plt.tight_layout()
plt.show()

