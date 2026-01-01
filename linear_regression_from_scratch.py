import torch

# Create some data
N = 10      # Data points
D_in = 1    # Input features
D_out = 1   # Output features

X = torch.randn(N, D_in)    # Input data

# Create target labels
true_W = torch.tensor([[2.0]])
true_b = torch.tensor(1.0)
y_true = X @ true_W + true_b + torch.randn(N, D_out) * 0.1 # Add a little noise

# The model's brain
# Initialize with random values
W = torch.randn(D_in, D_out, requires_grad=True)
b = torch.randn(1, requires_grad=True)

print(f"Initial weight W:\n {W}")
print(f"Initial bias b:\n {b}\n")

y_hat = X @ W + b   # Forward pass

print(f"Prediction y_hat (first 3 rows):\n {y_hat[:3]}")
print(f"True labels y_true (first 3 rows):\n {y_true[:3]}\n")

# Loss (Mean Squared Error)
squared_error = (y_hat - y_true) ** 2
loss = squared_error.mean()

print(f"Loss: {loss}")

loss.backward()     # Compute gradients
print(f"Gradient for W (dL/dW):\n {W.grad}")
print(f"Gradient for b (dL/db):\n {b.grad}\n")

# Hyperparameters
learning_rate = 0.01
epochs = 100

# Training loop
for epoch in range(epochs):
    y_hat = X @ W + b   # Forward pass
    loss = torch.mean((y_hat - y_true) ** 2)

    loss.backward()     # Backward pass

    # Update parameters. no_grad() tell PyTorch to not track these parameter updates
    # because we are manually updating them.
    with torch.no_grad():
        W -= learning_rate * W.grad
        b -= learning_rate * b.grad

    if epoch % 10 == 0:
        print(f"Epoch {epoch:02d}: Loss={loss.item():.4f}, W={W.item():.3f}, b={b.item():.3f}")

    # Reset gradients to 0
    W.grad.zero_()
    b.grad.zero_()

print(f"\nFinal parameters: W={W.item():.3f}, b={b.item():.3f}")
print(f"True parameters: W={true_W.item()}, b={true_b}")

