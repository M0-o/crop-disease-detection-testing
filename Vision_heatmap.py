#%%
import torch
from torch.utils import data
from torchvision import transforms, datasets
import numpy as np
import cv2

from models.Shallow_CNN import ShallowCNN
from models.Shallow_CNN_GAP import ShallowCNN_GAP
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 39   # must match what you trained with
IMG_SIZE = 128      # must match training

# Same preprocessing used during training — NOT ImageNet's numbers
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

# A "dataset" containing just the one image you want a heatmap for
dataset = datasets.ImageFolder(root="./heatmap_test/", transform=transform)
dataloader = data.DataLoader(dataset=dataset, shuffle=False, batch_size=1)

model = ShallowCNN_GAP(num_classes=NUM_CLASSES)
state_dict = torch.load("gap-stacked-convolutions-cnn.pth", weights_only=True)
model.load_state_dict(state_dict)
model = model.to(device)
model.eval()

img_tensor, _ = next(iter(dataloader))


def generate_dynamic_gradcam(model, input_tensor):
    """
    Produces a heatmap showing which parts of the image mattered most
    for the model's top predicted class.
    """

    input_tensor = input_tensor.to(device)
    with torch.set_grad_enabled(True):
        # 1. Run the image through the model normally
        output = model(input_tensor)

        # 2. Find whichever class the model is most confident about
        pred_idx = output.argmax(dim=1).item()
        score = output[0, pred_idx]

        # 3. Backpropagate from that single score. This is what fills in
        #    model.gradients via the hook we set in forward().
        model.zero_grad()
        score.backward()

        # 4. Read back what the forward/backward pass captured
        gradients = model.get_activations_gradient()   # shape: [1, 128, 32, 32]
        activations = model.get_activations()          # shape: [1, 128, 32, 32]

        if gradients is None or activations is None:
            raise RuntimeError("Hooks didn't capture anything — check forward() ran.")

        # 5. Average each channel's gradient into one "importance" number
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # [1, 128, 1, 1]

        # 6. Weight each feature map by its importance, then add them together
        cam = torch.sum(weights * activations, dim=1).squeeze(0)  # [32, 32]

        # 7. Keep only the parts that pushed the score up (ignore negative ones)
        cam = torch.clamp(cam, min=0)

        # 8. Squash values to a clean 0-1 range so they map nicely to colors
        cam_max = cam.max()
        if cam_max > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        prob = torch.softmax(output, 1)[0, pred_idx].item()
        # .detach() is required here — cam still carries gradient tracking
        # from the forward pass, and .numpy() refuses to convert that directly.
        return cam.detach().cpu().numpy(), pred_idx , prob


heatmap, predicted_class_id , prob = generate_dynamic_gradcam(model, img_tensor)

# Load the SAME image the dataloader used, to draw the heatmap on top of it
sample_path = dataset.samples[0][0]
orig_img = cv2.imread(sample_path)

heatmap_resized = cv2.resize(heatmap, (orig_img.shape[1], orig_img.shape[0]))
heatmap_colored = np.uint8(255 * heatmap_resized)
heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)

superimposed_img = np.uint8(heatmap_colored * 0.4 + orig_img * 0.6)
result = cv2.imwrite("./map4.jpg", superimposed_img)
print(result)
print(f"Predicted class index: {predicted_class_id}")
print(f"Predicted class probability: {prob:.4f}")
#%%
import torch.nn.functional as F

@torch.no_grad()
def occlusion_map(model, img, target, patch=16, stride=8, fill=0.0):
    """img: (1, 3, H, W) normalized tensor. Returns an (H, W) map of
    log-prob drop for `target` when each region is grayed out."""
    model.eval()
    img = img.to(device)
    base = F.log_softmax(model(img), 1)[0, target].item()
    _, _, H, W = img.shape

    positions = [(i, j) for i in range(0, H - patch + 1, stride)
                        for j in range(0, W - patch + 1, stride)]
    batch = img.repeat(len(positions), 1, 1, 1)
    for k, (i, j) in enumerate(positions):
        batch[k, :, i:i+patch, j:j+patch] = fill   # 0.0 = mean gray after Normalize

    scores = torch.cat([F.log_softmax(model(b), 1)[:, target] for b in batch.split(64)])
    drops = (base - scores).cpu()

    heat, count = torch.zeros(H, W), torch.zeros(H, W)
    for (i, j), d in zip(positions, drops):
        heat[i:i+patch, j:j+patch] += d
        count[i:i+patch, j:j+patch] += 1
    return (heat / count).numpy()
#%%
from matplotlib import pyplot as plt

dataset = datasets.ImageFolder(root="./data/val", transform=transform)
test_loader_bs1 = data.DataLoader(dataset=dataset, shuffle=True, batch_size=1,   generator=torch.Generator().manual_seed(0))

cams, imgs = [], []
for i, (X, _) in enumerate(test_loader_bs1):
    if i == 300:
        break
    X = X.to(device)
    cam, idx , prob = generate_dynamic_gradcam(model, X)
    cams.append(cam)
    imgs.append((X[0].cpu() * 0.5 + 0.5).permute(1, 2, 0).numpy())  # undo Normalize

mean_cam = np.mean(cams, axis=0)
mean_img = np.mean(imgs, axis=0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.imshow(mean_img)
ax1.set_title("Average input (where leaves are)")
im = ax2.imshow(mean_cam, cmap="jet")
ax2.set_title("Average Grad-CAM (where the model looks)")
fig.colorbar(im, ax=ax2)
for ax in (ax1, ax2):
    ax.axis("off")
plt.show()
#%%
img_tensor = img_tensor.to(device)
gradcam, pred_idx , prob= generate_dynamic_gradcam(model, img_tensor)
occ = occlusion_map(model, img_tensor, pred_idx)

orig = cv2.cvtColor(cv2.imread(dataset.samples[0][0]), cv2.COLOR_BGR2RGB)
h, w = orig.shape[:2]
gradcam_up = cv2.resize(gradcam, (w, h))
occ_up = cv2.resize(np.clip(occ, 0, None), (w, h))   # keep supporting regions only

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].imshow(orig)
axes[0].set_title(f"Input (pred {pred_idx})")
axes[1].imshow(orig)
axes[1].imshow(gradcam_up, cmap="jet", alpha=0.45)
axes[1].set_title("Grad-CAM")
axes[2].imshow(orig)
axes[2].imshow(occ_up, cmap="jet", alpha=0.45)
axes[2].set_title("Occlusion (log-prob drop)")
for ax in axes:
    ax.axis("off")
plt.show()
print("max drop:", occ.max(), " min:", occ.min())