from core.module import Module
from core.sequential import Sequential
from nn.convolution import Conv2D
from nn.normalization import BatchNorm
from nn.activation import ReLU
from nn.linear import Linear
from nn.pooling import GlobalAveragePool2D



class ResidualBlock(Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        downsampling = (in_channels != out_channels)
        stride = 2 if downsampling else 1

        self.conv1 = self.reg_module('Conv2D(0)', Conv2D(in_channels, out_channels, 
                                                         kernel_size=3, stride=stride, padding=1))

        self.bn1 = self.reg_module('BatchNorm(0)', BatchNorm(out_channels))
        self.relu1 = self.reg_module('ReLu(0)', ReLU())

        self.conv2 = self.reg_module('Conv2D(1)', Conv2D(out_channels, out_channels,
                                                         kernel_size=3, stride=1, padding=1))

        self.bn2 = self.reg_module('BatchNorm(1)', BatchNorm(out_channels))

        if downsampling:
            self.proj_conv = self.reg_module('Conv2D(2)', Conv2D(in_channels, out_channels,
                                                                 kernel_size=1, stride=stride, padding=0))
            self.proj_bn = self.reg_module('BatchNorm(2)', BatchNorm(out_channels))
        else:
            self.proj_conv = None
            self.proj_bn = None

        self.relu2 = self.reg_module('ReLu(2)', ReLU())


    def forward(self, x):

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.proj_conv:
            skip = self.proj_conv(x)
            skip = self.proj_bn(skip)
        else:
            skip = x

        out = out + skip
        out = self.relu2(out)

        return out
    

    def backward(self, out_grad):
        
        grad = self.relu2.backward(out_grad)

        skip_grad = grad.clone()
        main_grad = grad.clone()

        if self.proj_conv:
            skip_grad = self.proj_bn.backward(skip_grad)
            skip_grad = self.proj_conv.backward(skip_grad)

        main_grad = self.bn2.backward(main_grad)
        main_grad = self.conv2.backward(main_grad)
        main_grad = self.relu1.backward(main_grad)
        main_grad = self.bn1.backward(main_grad)
        main_grad = self.conv1.backward(main_grad)

        in_grad = main_grad + skip_grad

        return in_grad
    


class ResNet20(Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()

        self.stem = self.reg_module('Sequential(0)', Sequential(
            Conv2D(in_channels, 16, kernel_size=3, stride=1, padding=1),
            BatchNorm(16),
            ReLU()
        ))

        self.stage1 = self.reg_module('Sequential(1)', Sequential(
            ResidualBlock(16, 16),
            ResidualBlock(16, 16),
            ResidualBlock(16, 16)
        ))

        self.stage2 = self.reg_module('Sequential(2)', Sequential(
            ResidualBlock(16, 32),
            ResidualBlock(32, 32),
            ResidualBlock(32, 32)
        ))
        
        self.stage3 = self.reg_module('Sequential(3)', Sequential(
            ResidualBlock(32, 64),
            ResidualBlock(64, 64),
            ResidualBlock(64, 64)
        ))

        self.gap = self.reg_module("GlobalAveragePooling()", GlobalAveragePool2D())
        self.fc = self.reg_module("Linear()", Linear(64, num_classes))


    def forward(self, x):

        out = self.stem(x)
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        out = self.gap(out)
        out = self.fc(out)

        return out


    def backward(self, out_grad):

        grad = self.fc.backward(out_grad)
        grad = self.gap.backward(grad)
        grad = self.stage3.backward(grad)
        grad = self.stage2.backward(grad)
        grad = self.stage1.backward(grad)
        in_grad = self.stem.backward(grad)

        return in_grad