import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_squared_error

# 1. FIXED: Modern way to access learning rate
# This avoids the 'AttributeError' by using the standard property name
current_lr = model.optimizer.learning_rate
if hasattr(current_lr, 'numpy'):
    current_lr = current_lr.numpy()

print(f"Resuming training... Current Learning Rate: {current_lr:.6f}")

# 2. CONTINUE TRAINING
history_cont = model.fit(
    X_train_final, y_train_final,
    epochs=10, 
    batch_size=256, 
    validation_data=(X_val_final, y_val_final),
    shuffle=False, 
    callbacks=[early_stop, reduce_lr]
)


y_val_pred_scaled = model.predict(X_val_final)
y_val_pred_reshaped = y_val_pred_scaled.reshape(-1, 1)
y_val_pred = scaler_y.inverse_transform(y_val_pred_reshaped).flatten()
y_val_actual = np.array(y_val[48:]).flatten()

min_len = min(len(y_val_actual), len(y_val_pred))
y_val_actual = y_val_actual[:min_len]
y_val_pred = y_val_pred[:min_len]

from sklearn.metrics import mean_squared_error
new_rmse = np.sqrt(mean_squared_error(y_val_actual, y_val_pred))
print(f"\nUpdated Validation RMSE: {new_rmse:.2f} MW")



import matplotlib.pyplot as plt

plt.figure(figsize=(15, 6))

# We'll plot a snapshot (e.g., first 5 days / 240 steps) to see the detail
snapshot = 240 
plt.plot(y_val_actual[:snapshot], label='Actual Demand', color='#1f77b4', linewidth=2)
plt.plot(y_val_pred[:snapshot], label='Predicted Demand', color='#d62728', linestyle='--', linewidth=2)

plt.title(f'Validation Set: Actual vs Predicted (RMSE: {new_rmse:.2f} MW)', fontsize=14)
plt.xlabel('Time Steps (Half-Hourly)', fontsize=12)
plt.ylabel('Demand (MW)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
