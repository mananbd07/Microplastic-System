import torch
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from model import SpectroNet
from sklearn.model_selection import train_test_split
import joblib

print("Loading synthetic dataset...")
df = pd.read_csv('synthetic_spectro_data.csv')

X = df.drop('Label', axis=1).values
y = df['Label'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Scaling data...")
scaler = joblib.load('scaler.pkl')
X_test = scaler.transform(X_test)

X_test_t = torch.FloatTensor(X_test)
y_test_t = torch.LongTensor(y_test)

test_dataset = TensorDataset(X_test_t, y_test_t)
test_loader = DataLoader(test_dataset, batch_size=2048, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
model = SpectroNet().to(device)
model.load_state_dict(torch.load('spectro_model.pth', map_location=device, weights_only=True))
model.eval()

print("Evaluating...")
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

val_acc = 100 * correct / total
print(f"Validation Accuracy: {val_acc:.2f}%")
