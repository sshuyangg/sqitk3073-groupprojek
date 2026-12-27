import sqlite3
import pandas as pd

#Read cleaned data
df=pd.read_csv("clean_data.csv")

#connect to database
conn=sqlite3.connect("sales_database.db")

#create table and insert data
df.to_sql("sales_data",conn,if_exists="replace",index=False)
print("Data inserted successfully")

# Query 1: Count total records

query1 = """
SELECT COUNT(*) FROM sales_data
"""

result1 = pd.read_sql_query(query1, conn)

print("Total Records:")
print(result1)

# Query 2: Total sales

query2 = """
SELECT SUM(sales) AS total_sales
FROM sales_data
"""

result2 = pd.read_sql_query(query2, conn)

print("\nTotal Sales:")
print(result2)

# Query 3: Yearly sales

query3 = """
SELECT year, SUM(sales) AS total_sales
FROM sales_data
GROUP BY year
ORDER BY year
"""

result3 = pd.read_sql_query(query3, conn)

print("\nYearly Sales:")
print(result3)

# Query 4: Monthly sales

query4 = """
SELECT date, sales
FROM sales_data
ORDER BY date
"""

result4 = pd.read_sql_query(query4, conn)

print("\nMonthly Sales:")
print(result4)

# Query 5: Sales by division

query5 = """
SELECT division, SUM(sales) AS total_sales
FROM sales_data
GROUP BY division
ORDER BY division
"""

result5 = pd.read_sql_query(query5, conn)

print("\nSales by Division:")
print(result5)

#company sales table (simulated data)
company=pd.read_csv("company_sales.csv")
company.to_sql("company_sales",conn,if_exists="replace",index=False)

query6 = """
SELECT s.date, c.company_sales, s.sales As industry_sales
FROM sales_data s
JOIN company_sales c ON s.date = c.date
ORDER BY s.date
"""

#close database
conn.close()

print("\nDatabase operations completed!")