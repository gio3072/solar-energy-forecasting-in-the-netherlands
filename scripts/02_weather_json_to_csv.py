# Herkomst: iCloud Drive, Master Data science/Thesis (oktober 2024). Niet opnieuw gedraaid voor de repo.
# Leest weather data 2021.json t/m 2024.json uit je Downloads-map.

# Load knmi data from 01/01/2021 to 16/10/2024 from json 
import json
import os
import pandas as pd


# Define the path to your downloads folder
downloads_folder = os.path.expanduser('~/Downloads')

# List of files to read
json_files = ['weather data 2021.json', 'weather data 2022.json', 'weather data 2023.json', 'weather data 2024.json']

# Initialize an empty list to store data
data = []

# Loop through each file and read the JSON data
for file in json_files:
    file_path = os.path.join(downloads_folder, file)
    with open(file_path, 'r') as f:
        json_data = json.load(f)
        # Flatten the JSON data
        flattened_data = pd.json_normalize(json_data)
        data.append(flattened_data)

# Combine the JSON into a single DataFrame
df = pd.concat(data, ignore_index=True)


# Print the combined data
print(df)

# Save the combined data to a CSV file
df.to_csv('weather_data.csv', index=False)
