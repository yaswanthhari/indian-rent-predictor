import pandas as pd
import requests
import os

def download_data(url, save_path):
    print(f"Downloading Indian House Rent data from {url}...")
    try:
        response = requests.get(url)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            print(f"Data saved to {save_path}")
        else:
            print(f"Failed to download data. Status code: {response.status_code}")
            # Fallback to local creation if needed
    except Exception as e:
        print(f"Error during download: {e}")

def load_data(file_path):
    # The URL for the Indian House Rent dataset (Verified working link)
    url = "https://raw.githubusercontent.com/rajitha2020/House-Rent-SQL-Data-Exploration/master/House_Rent_Dataset.csv"
    
    if not os.path.exists(file_path):
        download_data(url, file_path)
    
    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} rows from Indian Dataset.")
    print("Columns:", df.columns.tolist())
    return df


