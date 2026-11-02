from torch import nn

class Stem(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Stem, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels , stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2, groups=in_channels, bias=False,  stride=stride)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False , stride=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class StackedDepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, n_convs=2):
        super(StackedDepthwiseSeparableConv, self).__init__()
        layers = []
        for i in range(n_convs):
            layers.append(DepthwiseSeparableConv(in_channels , out_channels if i == n_convs - 1 else in_channels , stride= 2 if i == (n_convs - 1) else 1))

        self.stack = nn.Sequential(*layers)

    def forward(self, x):
        return self.stack(x)

class StackedDepthwiseSeparableConvGapCNN(nn.Module):
    def __init__(self, num_classes=38):
        super(StackedDepthwiseSeparableConvGapCNN, self).__init__()


        self.features = nn.Sequential(
            Stem(3, 32),
            StackedDepthwiseSeparableConv(32, 64 ),
            StackedDepthwiseSeparableConv(64, 128),
        )


        # Classifier: turns the shrunk feature maps into a score per class
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # Global Average Pooling (GAP)
            nn.Flatten(),
            nn.Linear(128,num_classes),
        )

    def forward(self, x):
        x = self.features(x)

        return self.classifier(x)


def grad_cam(model, x, target=None):
    """
    Grad-CAM without hooks. Run it on the EAGER model (not the torch.compile'd wrapper;
    both share the same weights).

    x: (B, 3, H, W). target: class index per image (default: predicted class).
    Returns (cam, logits): cam is (B, 1, H, W) scaled to [0, 1].
    """
    was_training = model.training
    model.eval()  # BN uses running stats -> images don't affect each other
    with torch.enable_grad():
        feats = model.features(x)  # (B, 128, h, w): what your hook used to capture
        feats.retain_grad()  # ask autograd to keep .grad on this non-leaf tensor
        logits = model.classifier(feats)
        if target is None:
            target = logits.argmax(1)
        model.zero_grad(set_to_none=True)
        logits.gather(1, target[:, None]).sum().backward()

    weights = feats.grad.mean(dim=(2, 3), keepdim=True)  # one weight per channel
    cam = F.relu((weights * feats.detach()).sum(1, keepdim=True))  # weighted sum of channels
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam - cam.amin(dim=(2, 3), keepdim=True)
    cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    model.train(was_training)
    return cam.detach(), logits.detach()