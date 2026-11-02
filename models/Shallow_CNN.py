from torch import nn


class ShallowCNN(nn.Module):
    def __init__(self, num_classes=38):
        super(ShallowCNN, self).__init__()

        # Convolutional feature extractor: scans the image and builds up
        # "feature maps" — stacks of numbers representing patterns the
        # network notices (edges, colors, textures, shapes).
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 128x128 -> 64x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 64x64 -> 32x32
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # One more shrink step before classifying
        self.max_pool = nn.MaxPool2d(2, 2)  # 32x32 -> 16x16

        # Classifier: turns the shrunk feature maps into a score per class
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

        # Only used later, for Grad-CAM — not needed for normal training
        self.gradients = None
        self.activations = None

    def activations_hook(self, grad):
        # PyTorch calls this by itself during .backward(), handing us the
        # gradient that flowed back into the conv output. We just save it.
        self.gradients = grad

    def get_activations_gradient(self):
        return self.gradients

    def get_activations(self):
        return self.activations

    def forward(self, x):
        x = self.features(x)

        if x.requires_grad:
            x.register_hook(self.activations_hook)

        self.activations = x                      # remember the feature maps themselves

        pooled = self.max_pool(x)
        pooled = pooled.view(pooled.size(0), -1)  # flatten per-sample, keep batch size intact

        return self.classifier(pooled)