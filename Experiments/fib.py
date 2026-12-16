import torch
import torch.nn as nn
import numpy as np

# 1. Generate the sequence
def generate_fibonacci(n):
    fib = [0, 1]
    for i in range(2, n):
        fib.append(fib[-1] + fib[-2])
    return fib

fib_sequence = generate_fibonacci(1400)

# 2. Log-Normalization (FIXED: Removed float16 cast!)
# Use native Python float (float64) to handle large numbers
fib_log = [np.log1p(float(f)) for f in fib_sequence]  # ← Changed this line
max_log = max(fib_log)
fib_normalized = [f / max_log for f in fib_log]

x, y = [], []
seq_length = 10

# 3. Create Sliding Windows
for i in range(len(fib_normalized) - seq_length):
    window = [[fib_normalized[i+j]] for j in range(seq_length)]
    x.append(window)
    y.append([fib_normalized[i+seq_length]])

x_tensor = torch.tensor(x, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)

# Split into train/test
split = 40
x_train, x_test = x_tensor[:split], x_tensor[split:]
y_train, y_test = y_tensor[:split], y_tensor[split:]

# 4. The Model
class SimpleFibRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(input_size=1, hidden_size=16, num_layers=1, batch_first=True, bias=False)
        self.fc = nn.Linear(16, 1)
        
    def forward(self, x):
        out, hn = self.rnn(x)
        last_step = out[:, -1, :]
        return self.fc(last_step)

model = SimpleFibRNN()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 5. Training Loop
print("Training...")
for epoch in range(500):
    model.train()
    optimizer.zero_grad()
    
    output = model(x_train)
    loss = criterion(output, y_train)
    
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 100 == 0:
        print(f'Epoch {epoch+1}, Loss: {loss.item():.6f}')

# 6. Evaluation
print("\nTesting...")
model.eval()
with torch.no_grad():
    test_predictions = model(x_test)

# Denormalize
test_pred_denorm = np.expm1(test_predictions.numpy() * max_log)
y_test_denorm = np.expm1(y_test.numpy() * max_log)

# Print Results
print("\nPredictions vs Real (First 10 test samples):")
print("-" * 70)
for i in range(min(100, len(test_pred_denorm))):
    pred_val = test_pred_denorm[i][0]  # Keep as float first
    real_val = y_test_denorm[i][0]
    
    if real_val != 0:
        error = abs(pred_val - real_val) / real_val * 100
    else:
        error = 0.0
    
    # Format large numbers nicely
    print(f"Pred: {pred_val:>20.2e} | Real: {real_val:>20.2e} | Error: {error:>6.2f}%")