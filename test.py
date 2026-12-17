def load_test_dataset():

    df = pd.read_csv(r"C:\Users\Kornika\Desktop\Files\Society Tasks\MACS DTU\Delhi Power consumption\test.csv")
    
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    df = df.sort_values(['Date', 'Period']).reset_index(drop=True)

    df['month'] = df['Date'].dt.month
    df['day_of_week'] = df['Date'].dt.dayofweek
    
    df['period_sin'] = np.sin(2 * np.pi * df['Period'] / 48)
    df['period_cos'] = np.cos(2 * np.pi * df['Period'] / 48)

    if 'id' in df.columns:
        df_test = df_test.set_index('id')
    
    ffill_cols = ['Solar_Gen','Wind_Gen','Solar_Cap','Wind_Cap', 
        'Grid_reserve', 'Pump_Power','Weather_Description','Grid_Status']
    cols_to_ffill = [c for c in ffill_cols if c in df.columns]
    df[cols_to_ffill] = df[cols_to_ffill].ffill()
    
    if 'Holiday_Flag' in df.columns:
        df['Holiday_Flag'] = df['Holiday_Flag'].fillna(0)

    transmission_cols = ["Power_Gujarat", 'Power_Rajasthan','Power_UP',"Power_Haryana",'Power_Punjab','Power_Maharashtra']

    df = pd.get_dummies(df, columns=cols_to_ffill, drop_first=False)
    df = df.bfill()

    training_start_date = pd.to_datetime('2009-01-01') 
    df['date_numeric'] = (df['Date'] - training_start_date).dt.days
    
    #df['date_numeric'] = (df['Date'] - X['Date'].min()).dt.days

    original_ids = df['ID'].values if 'ID' in df.columns else np.arange(1, len(df) + 1)
    X_test_processed = df.drop(columns=['Date'], errors='ignore')

    return X_test_processed, original_ids

X_test_ready, test_ids = load_test_dataset()

feature_columns = X_train_numeric.columns.tolist()

last_48_history = X_val_numeric.tail(48)
X_test_combined = pd.concat([last_48_history, X_test_ready], axis=0)

X_test_aligned = X_test_combined.reindex(columns=X_train_numeric.columns)

# FIX: Fill any NaNs that snuck in
X_test_aligned = X_test_aligned.ffill().bfill().fillna(0) 

# 3. Double Check - This MUST be False before proceeding
print(f"Any NaNs remaining before scaling? {X_test_aligned.isna().any().any()}")

X_test_filtered = X_test_aligned[feature_columns]
X_test_filtered = X_test_aligned.reindex(columns=feature_columns, fill_value=0)
X_test_scaled = scaler.transform(X_test_filtered)
print(f"Shape going into sequence function: {X_test_scaled.shape}")

def create_sequences_with_buffer(data, window_size=48):
    X_seq = []
    for i in range(len(data) - window_size):
        X_seq.append(data[i : i + window_size])
    return np.array(X_seq)

X_test_final = create_sequences_with_buffer(X_test_scaled, window_size=48)

y_test_pred_scaled = model.predict(X_test_final)

y_pred_reshaped = y_test_pred_scaled.reshape(-1, 1)
y_test_pred_mw = scaler_y.inverse_transform(y_pred_reshaped).flatten()

y_test_pred_mw = pd.Series(y_test_pred_mw).ffill().fillna(0).values
y_test_pred_mw = np.maximum(y_test_pred_mw, 0) # Basic physical check

y_final = np.array(y_test_pred_mw).reshape(-1)

# 2. Ensure test_ids is also a flat 1D array of the same length
ids_final = np.array(test_ids).reshape(-1)

print(f"DEBUG: IDs length = {len(ids_final)}")
print(f"DEBUG: Predictions length = {len(y_final)}")

submission = pd.DataFrame({
    'ID': test_ids,
    'Delhi_Demand': y_test_pred_mw
})

submission.to_csv('submission8.csv', index=False)

print(f"Success! Predictions shifted into alignment with IDs 1 to {len(test_ids)}.")
print(f"Submission shape: {submission.shape}")

print("\n--- FINAL VERIFICATION ---")
print(f"Rows saved: {len(submission)}")
print(submission.head(10)) # Shows first 10 rows
