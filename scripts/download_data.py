"""Download the raw Rent the Runway dataset (Misra, Wan & McAuley, RecSys 2018)."""
import urllib.request

URL = "https://mcauleylab.ucsd.edu/public_datasets/data/renttherunway/renttherunway_final_data.json.gz"
urllib.request.urlretrieve(URL, "data/renttherunway_final_data.json.gz")
print("Downloaded to data/renttherunway_final_data.json.gz")
