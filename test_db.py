import duckdb
con = duckdb.connect("data/features/address_level.duckdb")
df = con.execute("SELECT category, COUNT(*) as n FROM address_features GROUP BY category").fetchdf()
print(df)
