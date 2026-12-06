import torch
import torch.nn as nn
import torch.nn.functional as F


class FC_MNIST(nn.Module):

    def __init__(
        self,
        input_dim: int = 28 * 28,
        width: int = 50,
        depth: int = 3,
        num_classes: int = 10,
        bias=False,
    ):
        super(FC_MNIST, self).__init__()
        self.input_dim = input_dim
        self.width = width
        self.depth = depth
        self.num_classes = num_classes

        layers = self.get_layers(bias=bias)

        self.fc = nn.Sequential(
            nn.Linear(self.input_dim, self.width, bias=bias),
            nn.ReLU(inplace=True),
            *layers,
            nn.Linear(self.width, self.num_classes, bias=bias),
        )

    def get_layers(self, bias=False):
        layers = []
        for i in range(self.depth - 2):
            layers.append(nn.Linear(self.width, self.width, bias=bias))
            layers.append(nn.ReLU(inplace=True))
        return layers

    def forward(self, x):
        x = x.view(x.size(0), self.input_dim)
        x = self.fc(x)
        return x


class FC_CIFAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(3072, 1024)
        self.linear2 = nn.Linear(1024, 512)
        self.linear3 = nn.Linear(512, 64)
        self.linear4 = nn.Linear(64, 64)
        self.linear5 = nn.Linear(64, 10)

    def forward(self, xb):
        # Flatten images into vectors
        out = xb.view(xb.size(0), -1)
        out = self.linear1(out)
        out = F.relu(out)
        out = self.linear2(out)
        out = F.relu(out)
        out = self.linear3(out)
        out = F.relu(out)
        out = self.linear4(out)
        out = F.relu(out)
        out = self.linear5(out)
        return out


class BHP_FCNN(nn.Module):

    def __init__(self, depth: int = 5, width: int = 50, input_dim: int = 13):
        super(BHP_FCNN, self).__init__()
        self.input_dim = input_dim
        self.width = width
        self.depth = depth

        layers = self.get_layers()

        self.fc = nn.Sequential(
            nn.Linear(self.input_dim, self.width, bias=True),
            nn.ReLU(inplace=True),
            *layers,
            nn.Linear(self.width, 1, bias=True),
        )

    def get_layers(self):
        layers = []
        for _ in range(self.depth - 2):
            layers.append(nn.Linear(self.width, self.width, bias=False))
            layers.append(nn.ReLU())
        return layers

    def forward(self, x):
        x = x.view(x.size(0), self.input_dim)
        x = self.fc(x)
        return x


class LeNet(nn.Module):
    def __init__(self, input_channels: int = 3, height: int = 32, width: int = 32):
        super(LeNet, self).__init__()

        self.input_channels = input_channels
        self.width = width
        self.height = height

        self.conv1 = nn.Conv2d(input_channels, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)

        first_layer_size = self.get_size()

        self.fc1 = nn.Linear(first_layer_size, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    @torch.no_grad()
    def get_size(self):
        # hack to get the size for the FC layer...
        x = torch.randn(1, self.input_channels, self.height, self.width)
        x = self.conv1(x)
        x = F.max_pool2d(x, 2)
        x = self.conv2(x)
        x = F.max_pool2d(x, 2)

        return x.view(-1).size(0)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class AlexNet(nn.Module):

    def __init__(
        self, input_height=32, input_width=32, input_channels=3, ch=64, num_classes=1000
    ):
        # ch is the scale factor for number of channels
        super(AlexNet, self).__init__()

        self.input_height = input_height
        self.input_width = input_width
        self.input_channels = input_channels

        self.features = nn.Sequential(
            nn.Conv2d(
                self.input_channels, out_channels=ch, kernel_size=4, stride=2, padding=2
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(ch, ch, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        self.size = self.get_size()
        a = torch.tensor(self.size).float()
        b = torch.tensor(2).float()
        self.width = int(a) * int(1 + torch.log(a) / torch.log(b))

        # Note: we removed the dropout to get a setting similar to other experiments
        self.classifier = nn.Sequential(
            # nn.Dropout(),
            nn.Linear(self.size, self.width),
            nn.ReLU(inplace=True),
            # nn.Dropout(),
            nn.Linear(self.width, self.width),
            nn.ReLU(inplace=True),
            nn.Linear(self.width, num_classes),
        )

    def get_size(self):
        # hack to get the size for the FC layer...
        x = torch.randn(1, self.input_channels, self.input_height, self.input_width)
        y = self.features(x)
        return y.view(-1).size(0)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def parameters_number(self):
        res = 0
        for p in self.parameters():
            p += p.flatten().shape[0]
        return res


def fc_bhp(**kwargs):
    return BHP_FCNN(**kwargs)


def fc_mnist(**kwargs):
    return FC_MNIST(**kwargs)


def fc_cifar(**kwargs):
    return FC_CIFAR(**kwargs)


def lenet(**kwargs):
    return LeNet(**kwargs)


def alexnet(**kwargs):
    return AlexNet(**kwargs)
