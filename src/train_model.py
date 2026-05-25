import joblib
from sklearn.svm import SVR

from data_preprocessing import X_train_scaled, y_train

# Train SVM Regression Model
model = SVR(kernel='rbf')

model.fit(X_train_scaled, y_train)

# Save Model
joblib.dump(model, 'models/svm_regression_model.pkl')

print("Model Trained and Saved Successfully")