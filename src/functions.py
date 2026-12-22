''' This script contains all the functions used across the notebooks.
    Everuything required to run is in here.'''

# Checking Nans and duplicates in each column
def check_Nans_Dups(df_input):

    print('Number of Nans in each column :')
    print(df_input.isnull().sum())
    print()
    print(f'Number of duplicates in the dataframe : {df_input.duplicated().sum()}')
    return

# Removing the outliers
def remove_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

# Handle wrap-around at the end of each day
def wrap_around(row):
    if pd.isnull(row['time_diff']):
        return 10  # Wrap to 10 hours between 8 PM and 6 AM
    return row['time_diff']

# Daylight filter
def is_daytime_seasonal(row):
    month = row['month']
    hour = row['hour']

    # Define daylight hours based on seasons
    if month in [3, 4, 5, 6, 7, 8, 9]:  # Spring/Summer (March to September)
        return 4 <= hour < 21  # 5 AM to 9 PM
    else:  # Autumn/Winter (October to February)
        return 7 <= hour < 18  # 7 AM to 5 PM

# Function to create windowed data with historical lag
def windowing(X_input, y_input, history_size):
    data = []
    labels = []
    for i in range(history_size, len(y_input)):
        data.append(X_input[i - history_size:i, :])
        labels.append(y_input[i])
    return np.array(data), np.array(labels).reshape(-1, 1)

def windowing_univariate(data, hist_size):
    X, y = [], []
    for i in range(len(data) - hist_size):
        X.append(data[i:i + hist_size])
        y.append(data[i + hist_size])
    return np.array(X), np.array(y)


# Define the persistence model
def persistence_model(y_previous, y_actual):
    """
    Returns persistence predictions where the forecast is equal to the last observed value.
    :param y_previous: Array of observed values (e.g., training data).
    :param steps: Number of steps to predict.
    :return: Array of predictions (persistence forecast).
    """
    return np.concatenate([y_previous[-1:], y_actual[:-1]])

# Function to calculate MAPE using adjusted approach for handling zeros
def percentage_error(actual, predicted):
    res = np.empty(actual.shape)
    for j in range(actual.shape[0]):
        if actual[j] != 0:
            res[j] = (actual[j] - predicted[j]) / actual[j]
        else:
            res[j] = predicted[j] / np.mean(actual)
    return res

def mean_absolute_percentage_error(y_true, y_pred): 
    return np.mean(np.abs(percentage_error(np.asarray(y_true), np.asarray(y_pred)))) * 100

# Calculating metrics regular
def evaluate_model(model, X_data, y_data, data_label):
    # Voorspellingen maken
    y_pred = model.predict(X_data)
    
    # Reshape de voorspellingen en daadwerkelijke waarden
    y_pred = y_pred.reshape(-1, 1)
    y_actual = y_data.reshape(-1, 1)
    
    # Inverse schaal transformatie
    y_pred_actual = scaler_y.inverse_transform(y_pred)
    y_actual_actual = scaler_y.inverse_transform(y_actual)
    
    # Reverse log transformatie
    y_pred_actual = np.exp(y_pred_actual)
    y_actual_actual = np.exp(y_actual_actual)
    
    # Bereken evaluatie metriek
    mae = mean_absolute_error(y_actual_actual, y_pred_actual)
    rmse = np.sqrt(mean_squared_error(y_actual_actual, y_pred_actual))
    mape = mean_absolute_percentage_error(y_actual_actual, y_pred_actual)
    
    # Resultaten printen
    print(f'{data_label} MAE: {round(mae, 3)}')
    print(f'{data_label} RMSE: {round(rmse, 3)}')
    print(f'{data_label} MAPE: {round(mape * 100, 2)}%')
    print()
    
    return mae, rmse, mape

#Calculating metrics ensemble function
def evaluate_predictions(y_pred, y_actual, data_label):
    # Reshape predictions and actual values
    y_pred = y_pred.reshape(-1, 1)
    y_actual = y_actual.reshape(-1, 1)
    
    # Inverse transform
    y_pred_actual = scaler_y.inverse_transform(y_pred)
    y_actual_actual = scaler_y.inverse_transform(y_actual)
    
    # Reverse log transformation if applicable
    y_pred_actual = np.exp(y_pred_actual)
    y_actual_actual = np.exp(y_actual_actual)
    
    # Calculate metrics
    mae = mean_absolute_error(y_actual_actual, y_pred_actual)
    rmse = np.sqrt(mean_squared_error(y_actual_actual, y_pred_actual))
    mape = mean_absolute_percentage_error(y_actual_actual, y_pred_actual)
    
    # Print results
    print(f'{data_label} MAE: {round(mae, 3)}')
    print(f'{data_label} RMSE: {round(rmse, 3)}')
    print(f'{data_label} MAPE: {round(mape * 100, 2)}%')
    print()
    
    return mae, rmse, mape
