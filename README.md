# Project_Risk-
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layerss import Dense, dropout 

model =Sequential ([
Dense(64, activation='relu', input_shape=(x_train.shape[1],)),
Dropout(0.3),
Dense(32, activation='relu'),
Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy']) 
history=model.fit(X_train, y_train, epochs=30, validation_data=(X_val, y_val))

plt.plot(history.history['accuracy'], label='tain')
plt.plot(history.history['val_accuracy'], label='validation')
plt.legend(0
plt.title("Model Training Progress")
