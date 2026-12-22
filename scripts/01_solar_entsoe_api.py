# Herkomst: iCloud Drive, Master Data science/Thesis (oktober 2024). Niet opnieuw gedraaid voor de repo.
# Zet ENTSOE_API_KEY in .env. De oorspronkelijke key is vervangen; vraag een nieuwe aan.

# SOLAR ENTSO-E API 

''' This script shows how to use the ENTSO-E API to get solar data.
The script uses the requests library to make a GET request to the ENTSO-E API and
returns the solar data in a JSON format.
The script requires a valid API key from ENTSO-E.
The script is written in Python 3.'''
# Import the required libraries
import requests
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime
import time
import os
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
# Define the API key
load_dotenv()
API_KEY = os.getenv("ENTSOE_API_KEY")  # staat in .env, nooit in Git


# Initialize an empty DataFrame to store all data
client = EntsoePandasClient(api_key=API_KEY)
start = pd.Timestamp('20210101', tz='Europe/Brussels')
end = pd.Timestamp('20241016', tz='Europe/Brussels')
country_code = 'NL'
psr_type = 'B16'
solar_data = client.query_generation(country_code, start=start, end=end, psr_type=psr_type)
print(solar_data.head())

# Save the data to a CSV file
solar_data.to_csv('solar_data.csv')

# explore the data
print(solar_data.info())
print(solar_data.describe())
print(solar_data.isnull().sum())
print(solar_data.columns)

# Convert the index to datetime 
solar_data.index = pd.to_datetime(solar_data.index)

# Resample the data to an hourly interval and sum values within each hour
hourly_data = solar_data.resample('H').sum()

# Print the resampled data
print(hourly_data.head())


