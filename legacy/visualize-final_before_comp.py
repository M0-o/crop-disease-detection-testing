import torch
import model_explorer
from models.final_architecture import StackedDepthwiseSeparableConvGapCNN

model = StackedDepthwiseSeparableConvGapCNN(num_classes=39)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model.load_state_dict(torch.load("final_arch.pth", weights_only=True, map_location=device))

model.eval()

# Model Explorer requires a static traced export program to render.
# Provide a dummy input tensor matching your exact expected input dimensions.
dummy_image = torch.rand(1, 3, 128, 128) * 2 - 1
example_inputs = (dummy_image,)
exported_program = torch.export.export(model, example_inputs)

# ==========================================
# 4. Spin up the Browser Visualizer
# ==========================================
print("Launching Model Explorer web server...")
print("Open your browser and navigate to http://localhost:8080 if a tab does not open automatically.")

# This boots the server and automatically attempts to open a browser window
model_explorer.visualize_pytorch(
    name='My_PyTorch_Model',
    exported_program=exported_program,
    host='localhost',
    port=8080
)
