import torch
import torch.nn as nn
import torch.optim as optim

class LinearRegressionModel(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear_layer = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear_layer(x)

model = LinearRegressionModel(in_features=1, out_features=1)
print("Model Architecture:")
print(model)


# Create some data
N = 10      # Data points
D_in = 1    # Input features
D_out = 1   # Output features

X = torch.randn(N, D_in)    # Input data

# Create target labels
true_W = torch.tensor([[2.0]])
true_b = torch.tensor(1.0)
y_true = X @ true_W + true_b + torch.randn(N, D_out) * 0.1 # Add a little noise


# Hyperparameters
learning_rate = 0.01
epochs = 100

# model.parameters() tells the optimizer which tensors to manage.
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
loss_fn = nn.MSELoss()

for epoch in range(epochs):
    y_hat = model(X)    # Forward pass

    loss = loss_fn(y_hat, y_true)

    optimizer.zero_grad()   # Zero out the gradients
    loss.backward()         # Compute gradients
    optimizer.step()        # Update parameters

    if epoch % 10 == 0:
        print(f"Epoch {epoch:02d}: Loss={loss.item():.4f}")
