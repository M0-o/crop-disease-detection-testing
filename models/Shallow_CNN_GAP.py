from torch import nn



def conv_block(in_channels, out_channels, n_convs=2):
    layers = []

    for i in range(n_convs):
        layers += [

            nn.Conv2d(in_channels if i == 0 else out_channels,out_channels,kernel_size=3 ,padding=1 , bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        ]

    return nn.Sequential(*layers)

class ShallowCNN_GAP(nn.Module):
    def __init__(self, num_classes=38):
        super(ShallowCNN_GAP, self).__init__()


        self.features = nn.Sequential(
            conv_block(3, 32), nn.MaxPool2d(2, 2),
            conv_block(32, 64 ), nn.MaxPool2d(2, 2),
            conv_block(64, 128), nn.MaxPool2d(2, 2),
            conv_block(128, 256),
        )


        # Classifier: turns the shrunk feature maps into a score per class
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # Global Average Pooling (GAP)
            nn.Flatten(),
            nn.Linear(256,num_classes),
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



        return self.classifier(x)