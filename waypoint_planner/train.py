import torch
import torch.nn as nn
import numpy as np
import os

DATASET_FILE = "spatial_planning_dataset.csv"

if not os.path.exists(DATASET_FILE):
    print(f"Error: {DATASET_FILE} not found. Run generate_dataset.py first.")
    exit()

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Training on device: {device}")

print("Loading dataset...")
data = np.loadtxt(DATASET_FILE, delimiter=",", dtype=np.float32)

X = torch.tensor(data[:, 0:6]).to(device)  # [start_j1, start_j2, target_j1, target_j2, obs_x, obs_y]
Y = torch.tensor(data[:, 6:10]).to(device) # [w1_j1, w1_j2, w2_j1, w2_j2]

# Define the Model
class WaypointPlannerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 4)
        )
    def forward(self, x): return self.net(x)

model = WaypointPlannerNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
loss_fn = nn.MSELoss()

print("Training the Neural Waypoint Planner...")
epochs = 10000
for epoch in range(epochs):
    optimizer.zero_grad()
    predictions = model(X)
    loss = loss_fn(predictions, Y)
    loss.backward()
    optimizer.step()
    
    if epoch % 500 == 0: 
        print(f"Epoch {epoch:04d} | Loss: {loss.item():.6f}")

print(f"Training complete. Final Loss: {loss.item():.6f}")

# Safe ONNX Export
print("Exporting to ONNX format...")
model.eval()
model.to("cpu")

dummy_input = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.5, 0.0]], device="cpu") 

torch.onnx.export(
    model, 
    dummy_input, 
    "waypoint_planner.onnx", 
    input_names=['spatial_state'], 
    output_names=['waypoints']
)

print("Successfully exported to waypoint_planner.onnx")