# Herkomst: iCloud Drive, Master Data science/Thesis (oktober 2024). Niet opnieuw gedraaid voor de repo.
# BEKENDE FOUT: de eerste regels laden `data`, maar daarna wordt `weather_data` gebruikt. Het script is een
# notebook-export en draait niet ongewijzigd. Ook de kolom 'Rainfall' die aan het eind wordt gedropt is
# eerder hernoemd naar 'Rainfall_Hourly_Sum'. Nog te repareren.

# Preprocessing of the weather data
import pandas as pd
import numpy as np

# Load the data
data = pd.read_csv('weather_data.csv')
data.head()
# Remove stations 225 and 277
weather_data = weather_data[~weather_data['station_code'].isin([225, 277])]
weather_data.head(24)

import pandas as pd


# Convert the 'date' column to datetime, providing the format to match your data
weather_data['date'] = pd.to_datetime(weather_data['date'], format="%Y-%m-%dT%H:%M:%S.%fZ")

# Adjust for hour == 24 by setting to hour 0 and shifting the date forward
weather_data.loc[weather_data['hour'] == 24, 'hour'] = 0
weather_data.loc[weather_data['hour'] == 0, 'date'] = weather_data['date'] + pd.Timedelta(days=1)

# Combine 'date' and 'hour' to create a 'datetime' column
weather_data['datetime'] = weather_data['date'] + pd.to_timedelta(weather_data['hour'], unit='H')

# Drop unnecessary columns if needed
weather_data = weather_data.drop(columns=['date', 'hour'])

# Check the result
print(weather_data.head())

# Set the 'datetime' column as the index
weather_data = weather_data.set_index('datetime')
weather_data.head()
weather_data.describe()
weather_data.info()

weather_data.rename(columns={
    'DD': 'Wind_Direction',
    'FH': 'Wind_Speed_Hourly_Avg',
    'T': 'Temperature_1.5m',
    'SQ': 'Sunshine_Duration',
    'Q': 'Global_Radiation',
    'DR': 'Rain_Duration',
    'RH': 'Rainfall_Hourly_Sum',
    'N': 'Cloud_Coverage',
    'U': 'Relative_Humidity',
    'M': 'Mist',
    'R': 'Rain',
    'S': 'Snow',
    'O': 'Thunderstorm',
    'Y': 'Ice_Formation'
}, inplace=True)

# Replace -1 values in the 'Rainfall' column with 0.5
weather_data['Rainfall_Hourly_Sum'] = weather_data['Rainfall_Hourly_Sum'].replace(-1, 0.5)
# Verify the changes
print(weather_data['Rainfall_Hourly_Sum'].unique())
print(weather_data['Rainfall_Hourly_Sum'].dtype)
negative_values = (weather_data < 0).sum()
print(negative_values)
# drop the rainfall column
weather_data = weather_data.drop(columns=['Rainfall'])
weather_data.info()
weather_data.head()

# Save the cleaned data
weather_data.to_csv('weather_data_cleaned.csv')



