import jittor as jt
import jittor.nn as nn

jt.flags.use_cuda = jt.has_cuda

class L_net(nn.Module):
    def __init__(self, in_channel, num):
        super().__init__()
        self.L_net = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channel, 8, 3, 1, 0),
            nn.ReLU(), 
            nn.ReflectionPad2d(1),
            nn.Conv2d(8, 32, 3, 1, 0),
            nn.ReLU(),               
            nn.ReflectionPad2d(1),
            nn.Conv2d(32, 64, 3, 1, 0),
            nn.ReLU(),               
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 32, 3, 1, 0),            
            nn.ReLU(),   
            nn.ReflectionPad2d(1),
            nn.Conv2d(32, 8, 3, 1, 0),
            nn.ReLU(),   
            nn.ReflectionPad2d(1),
            nn.Conv2d(8, in_channel, 3, 1, 0),
        )

    def execute(self, input):
        return jt.sigmoid(self.L_net(input) + input)

class R_net(nn.Module):
    def __init__(self, in_channel, num):
        super().__init__()
        self.R_net = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channel, 8, 3, 1, 0),
            nn.ReLU(), 
            nn.ReflectionPad2d(1),
            nn.Conv2d(8, 32, 3, 1, 0),
            nn.ReLU(),               
            nn.ReflectionPad2d(1),
            nn.Conv2d(32, 64, 3, 1, 0),
            nn.ReLU(),               
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 32, 3, 1, 0),            
            nn.ReLU(),   
            nn.ReflectionPad2d(1),
            nn.Conv2d(32, 8, 3, 1, 0),
            nn.ReLU(),   
            nn.ReflectionPad2d(1),
            nn.Conv2d(8, in_channel, 3, 1, 0),
        )

    def execute(self, input):
        return jt.sigmoid(self.R_net(input) + input)

class N_net(nn.Module):
    def __init__(self, in_channel, num):
        super().__init__()
        self.N_net = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channel, 8, 3, 1, 0),
            nn.ReLU(), 
            nn.ReflectionPad2d(1),
            nn.Conv2d(8,16, 3, 1, 0),
            nn.ReLU(), 
            nn.ReflectionPad2d(1),
            nn.Conv2d(16, 32, 3, 1, 0),
            nn.ReLU(),               
            nn.ReflectionPad2d(1),
            nn.Conv2d(32, 64, 3, 1, 0),
            nn.ReLU(),               
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 32, 3, 1, 0),            
            nn.ReLU(),   
            nn.ReflectionPad2d(1),
            nn.Conv2d(32, 16, 3, 1, 0),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(16, 8, 3, 1, 0),
            nn.ReLU(),     
            nn.ReflectionPad2d(1),
            nn.Conv2d(8, in_channel, 3, 1, 0),
        )

    def execute(self, input):
        return jt.sigmoid(self.N_net(input) + input)

class decomposer(nn.Module):
    def __init__(self, in_channel, num):
        super().__init__()        
        self.L_net = L_net(in_channel, num)
        self.R_net = R_net(in_channel, num)
        self.N_net = N_net(in_channel, num)        

    def execute(self, input):
        x = self.N_net(input)
        L = self.L_net(x)
        R = self.R_net(x)
        return L, R, x

class great_NET(nn.Module):
    def __init__(self, in_channel, num):
        super().__init__()
        self.decomposer_X = decomposer(in_channel, num)
        self.decomposer_Y = decomposer(in_channel, num)

    def execute(self, x, y):
        Lx, Rx, Nx = self.decomposer_X(x)
        Ly, Ry, Ny = self.decomposer_Y(y)
        R = Rx + Ry
        L = Lx + Ly
        f = L * R
        assert isinstance(f, jt.Var), "融合输出f"
        assert len(f.shape) == 4, f"融合输出f维度错误{f.shape}"
       
        return { 'Lx': Lx, 'Ly': Ly, 'Rx': Rx, 'Ry': Ry, 'Nx': Nx, 'Ny': Ny, 'f': f}

class Vgg16(nn.Module):
    def __init__(self):
        super(Vgg16, self).__init__()
        self.conv1_1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.conv3_3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.conv4_1 = nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.conv4_2 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.conv4_3 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

    def execute(self, X):
        
        if not isinstance(X, jt.Var):
            X = jt.array(X).float32()  
        assert len(X.shape) == 4, f"Vgg16输入需4维张量！当前维度：{X.shape}"
        b, c, h, w = X.shape
        if c == 1:
      
            X = X.repeat(1, 3, 1, 1)  
        elif c != 3:
            raise ValueError(f"Vgg16仅支持1/3通道输入！当前通道数：{c}")
        h = self.conv1_1(X)
        assert isinstance(h, jt.Var), "conv1_1输出不是Jittor Var！"
        h = jt.nn.relu(h)  
        h = self.conv1_2(h)
        assert isinstance(h, jt.Var), "conv1_2输出不是Jittor Var！"
        h = jt.nn.relu(h)
        relu1_2 = h
        h = jt.nn.max_pool2d(h, kernel_size=2, stride=2)
        h = self.conv2_1(h)
        h = jt.nn.relu(h)
        h = self.conv2_2(h)
        h = jt.nn.relu(h)
        relu2_2 = h
        h = jt.nn.max_pool2d(h, kernel_size=2, stride=2)
        h = self.conv3_1(h)
        h = jt.nn.relu(h)
        h = self.conv3_2(h)
        h = jt.nn.relu(h)
        h = self.conv3_3(h)
        h = jt.nn.relu(h)
        relu3_3 = h
        h = jt.nn.max_pool2d(h, kernel_size=2, stride=2)
        h = self.conv4_1(h)
        h = jt.nn.relu(h)
        h = self.conv4_2(h)
        h = jt.nn.relu(h)
        h = self.conv4_3(h)
        h = jt.nn.relu(h)
        relu4_3 = h
        return [relu1_2, relu2_2, relu3_3, relu4_3]