import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import time
from model import SpectroNet
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

def train_model():
    print("Loading synthetic dataset...")
    df = pd.read_csv('synthetic_spectro_data.csv')
    
    X = df.drop('Label', axis=1).values
    y = df['Label'].values
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale the data (critical for Neural Network stability)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Save the scaler so app_laptop.py can normalize incoming live data
    joblib.dump(scaler, 'scaler.pkl')
    
    # Convert to PyTorch Tensors
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test)
    
    # Create DataLoaders
    # Using a batch size of 2048 keeps the GPU busy
    batch_size = 2048 
    train_dataset = TensorDataset(X_train_t, y_train_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Setup Device & Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU Detected: {torch.cuda.get_device_name(0)}")
        
    model = SpectroNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 3000 # Run for 3000 epochs to ensure a 5-6 hour session
    print(f"Starting training for {epochs} epochs...")
    
    best_acc = 0.0
    start_time = time.time()
    
    try:
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                
            # Validation Phase
            model.eval()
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
            print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(train_loader):.4f} - Val Accuracy: {val_acc:.2f}%")
            
            # Checkpoint the best model
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), 'spectro_model.pth')
                
    except KeyboardInterrupt:
        print("\nTraining manually stopped by user.")
        
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time/60:.2f} minutes.")
    print(f"Best Validation Accuracy: {best_acc:.2f}%")
    print("Model weights saved to 'spectro_model.pth'")

if __name__ == '__main__':
    train_model()
