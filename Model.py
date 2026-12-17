import pandas as pd
import numpy as np

def load_dataset():

    df = pd.read_csv(r"C:\Users\Kornika\Desktop\Files\Society Tasks\MACS DTU\Delhi Power consumption\train.csv")
    
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    df = df.sort_values(['Date', 'Period']).reset_index(drop=True)

    df['month'] = df['Date'].dt.month
    df['day_of_week'] = df['Date'].dt.dayofweek
    
    df['period_sin'] = np.sin(2 * np.pi * df['Period'] / 48)
    df['period_cos'] = np.cos(2 * np.pi * df['Period'] / 48)

    if 'id' in df.columns:
        df_test = df_test.set_index('id')

    interp_cols = [
        'Solar_Gen','Wind_Gen','Solar_Cap','Wind_Cap', 
        'Grid_reserve', 'Pump_Power'
    ]
    
    cols_to_interp = [c for c in interp_cols if c in df.columns]
    df[cols_to_interp] = df[cols_to_interp].interpolate(method='linear')

    
    ffill_cols = ['Weather_Description','Grid_Status']
    cols_to_ffill = [c for c in ffill_cols if c in df.columns]
    df[cols_to_ffill] = df[cols_to_ffill].ffill()


    if 'Holiday_Flag' in df.columns:
        df['Holiday_Flag'] = df['Holiday_Flag'].fillna(0)


    transmission_cols = ["Power_Gujarat", 'Power_Rajasthan','Power_UP',"Power_Haryana",'Power_Punjab','Power_Maharashtra']
    for col in transmission_cols:
        df[col] = df[col].fillna(df[col].median())

    df = pd.get_dummies(df, columns=cols_to_ffill, drop_first=False)

    df = df.bfill()

    target_column = "Delhi_Demand"
    y = df[target_column].values
    X = df.drop(columns=[target_column])
    
    X['date_numeric'] = (X['Date'] - X['Date'].min()).dt.days

    

    return X, y

X, y = load_dataset()

val_year = 2023

train_indices = X[X['Date'].dt.year < val_year].index
val_indices = X[X['Date'].dt.year == val_year].index

X_train_raw = X.iloc[train_indices]
X_val_raw = X.iloc[val_indices]

y_train = y[train_indices]
y_val = y[val_indices]

X_train_numeric = X_train_raw.drop(columns=['Date'])
X_val_numeric = X_val_raw.drop(columns=['Date'])

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_numeric)
X_val_scaled = scaler.transform(X_val_numeric)

scaler_y = MinMaxScaler()
# We reshape to (-1, 1) because the scaler expects a 2D array
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))
y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1))

def create_sequences(X_data, y_data, window_size=48):
    X_seq, y_seq = [], []
    
    for i in range(len(X_data) - window_size):
        
        X_seq.append(X_data[i : i + window_size])
        y_seq.append(y_data[i + window_size])
        
    return np.array(X_seq), np.array(y_seq)

X_train_final, y_train_final = create_sequences(X_train_scaled, y_train_scaled, window_size=48)
X_val_final, y_val_final = create_sequences(X_val_scaled, y_val_scaled, window_size=48)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.metrics import RootMeanSquaredError
from tensorflow.keras.optimizers import Adam


num_features = X_train_final.shape[2] 

model = Sequential([
    # Input layer for sequences of 48 time steps (24 hours) with 18 features
    Input(shape=(48, num_features)),
    
    # Increased units to 256 for the first layer to handle 14 years of complexity
    LSTM(128, return_sequences=True, activation='tanh'),
    Dropout(0.2),
    
    # Second LSTM layer to refine temporal features
    LSTM(64, return_sequences=False, activation='tanh'),
    Dropout(0.2),
    
    # Using 'elu' instead of 'relu' as requested
    Dense(32, activation='elu'),
    Dense(16, activation='elu'),
    
    # Final output layer for Delhi_Demand
    Dense(1)
])

# Use RMSE for evaluation
model.compile(
    optimizer= Adam(learning_rate=0.0001),
    loss='mse', # MSE is the standard loss, RMSE is used for monitoring
    metrics=[RootMeanSquaredError(name='rmse')]
)

model.summary()


from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Stop if validation RMSE doesn't improve for 10 epochs
early_stop = EarlyStopping(
    monitor='val_rmse', 
    patience=5, 
    restore_best_weights=True
)

# Reduce learning rate if training plateaus
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', 
    factor=0.2, 
    patience=3, 
    min_lr=0.00001
)

history = model.fit(
    X_train_final, y_train_final,
    epochs=10, 
    batch_size=1024, # Efficient for large datasets
    validation_data=(X_val_final, y_val_final),
    shuffle=False, 
    callbacks=[early_stop, reduce_lr]
)

import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# 1. Get predictions (will be between 0 and 1)
y_pred_scaled = model.predict(X_val_final)

# 2. Reverse the scaling to get actual Megawatts
y_pred = scaler_y.inverse_transform(y_pred_scaled)

y_actual = y_val[48:]

final_rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
print(f"\nFinal Validation RMSE: {final_rmse:.2f} MW")

plt.figure(figsize=(16, 8))

snapshot_limit = 480 

plt.plot(y_actual[:snapshot_limit], label='Actual Delhi Demand', color='tab:blue', linewidth=2, alpha=0.8)
plt.plot(y_pred[:snapshot_limit], label='Predicted Delhi Demand', color='tab:red', linestyle='--', linewidth=2)

plt.title(f'Delhi Power Demand Prediction - {val_year} Validation Set Snapshot', fontsize=14)
plt.xlabel('Time Step (Half-Hourly Periods)', fontsize=12)
plt.ylabel('Demand (MW)', fontsize=12)
plt.legend(loc='upper right')
plt.grid(True, which='both', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(history.history['rmse'], label='Train RMSE')
plt.plot(history.history['val_rmse'], label='Val RMSE')
plt.title('Model Training Progress (RMSE)')
plt.xlabel('Epochs')
plt.ylabel('RMSE (MW)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
