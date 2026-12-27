import pandas as pd
import requests

url = "https://api.data.gov.my/opendosm?id=iowrt_2d"
response = requests.get(url, timeout=30)
response.raise_for_status()

df = pd.DataFrame(response.json())
car = df[(df["series"] == "abs") & (df["division"].astype(int) == 45)]
print("Months:", len(car), "Latest:", car["date"].max())

df.to_csv("raw_data.csv", index=False)
print("Saved raw_data.csv")