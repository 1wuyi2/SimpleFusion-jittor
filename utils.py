import random
import numpy as np
import jittor as jt
import scipy.io as sio
import cv2
import os
from os import listdir
from os.path import join
from args import Args as args

# 全局常量
EPSILON = 1e-5
jt.flags.use_cuda = args.cuda_flag  

def list_images(directory):
    """列出目录下所有图像路径和名称（适配Windows路径）"""
    images = []
    names = []
    # 处理Windows目录遍历，兼容中文路径
    dir_files = [f for f in listdir(directory) if os.path.isfile(join(directory, f))]
    dir_files.sort()
    for file in dir_files:
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
            images.append(join(directory, file))
            names.append(file.split('.')[0])
    return images, names

def load_dataset(image_path, BATCH_SIZE, num_imgs=None):
    """加载数据集并分批次"""
    if num_imgs is None:
        num_imgs = len(image_path)
    original_imgs_path = image_path[:num_imgs]
    random.shuffle(original_imgs_path)
    
    mod = num_imgs % BATCH_SIZE
    if mod > 0:
        original_imgs_path = original_imgs_path[:-mod]
    batches = int(len(original_imgs_path) // BATCH_SIZE)
    return original_imgs_path, batches

def get_image(path, height=None, width=None, flag=False):

    from args import Args as args
    height = args.Height  
    width = args.Width   
    
    mode = cv2.IMREAD_COLOR if flag else cv2.IMREAD_GRAYSCALE
    image = cv2.imread(path, mode)

    if height and width:
        image = cv2.resize(image, (width, height)) 
    return image

def get_train_images(paths, height=None, width=None, flag=False):
    from args import Args as args
    height = args.Height
    width = args.Width
    
    if isinstance(paths, str):
        paths = [paths]
    images = []
    for path in paths:
        image = get_image(path, height, width, flag)
        image = image / 255.0
        if flag:
            image = np.transpose(image, (2, 0, 1))
        else:
           
            image = np.reshape(image, [1, height, width])
        images.append(image)
 
    images = np.stack(images, axis=0)
    return jt.array(images).float32()

def save_image(img_fusion, output_path):
  
    img_fusion = img_fusion.data[0]
   
    img_fusion = (img_fusion - np.min(img_fusion)) / (np.max(img_fusion) - np.min(img_fusion) + EPSILON) * 255
    
    img_fusion = img_fusion.transpose(1, 2, 0).astype('uint8')
    
    if img_fusion.shape[2] == 1:
        img_fusion = img_fusion.reshape([img_fusion.shape[0], img_fusion.shape[1]])
   
    cv2.imwrite(output_path, img_fusion)

def gram_matrix(y):
    if not isinstance(y, jt.Var):
        y = jt.array(y).float32()
    
    assert len(y.shape) == 4, f"Gram矩阵输入需4维张量！当前维度：{y.shape}"
    b, ch, h, w = y.shape
    
    
    features = y.reshape(b, ch, h * w)
    assert len(features.shape) == 3, f"features需3维！当前维度：{features.shape}"
    
    features_t = features.transpose(1, 2)  # [b, ch, n] → [b, n, ch]
    assert features_t.shape == (b, h*w, ch), f"transpose维度错误！预期{(b, h*w, ch)}，实际{features_t.shape}"
    

    gram = jt.bmm(features, features_t) / (ch * h * w)
    

    assert gram.shape == (b, ch, ch), f"Gram矩阵输出维度错误！预期{(b, ch, ch)}，实际{gram.shape}"
    return gram



def normalize_tensor(tensor):
    """张量归一化（Jittor版）"""
    b, ch, h, w = tensor.shape
    tensor_v = tensor.reshape(b, -1)

    t_min = jt.min(tensor_v, dim=1)[0]
    t_max = jt.max(tensor_v, dim=1)[0]

    t_min = t_min.reshape(b, 1, 1, 1).repeat(1, ch, h, w)
    t_max = t_max.reshape(b, 1, 1, 1).repeat(1, ch, h, w)
    tensor = (tensor - t_min) / (t_max - t_min + EPSILON)
    return tensor

def init_vgg16(vgg, model_dir):
    """初始化VGG16权重（PyTorch权重转Jittor，适配Windows路径）"""
    import torch  
    vgg_path = join(model_dir, "vgg16.pth")

    vgg_load = torch.load(vgg_path, map_location='cpu')
    count = 0
    for name, param in vgg_load.items():
        if count >= 20: 
            break
   
        param_jt = jt.array(param.cpu().numpy())
     
        if count == 0: vgg.conv1_1.weight = param_jt
        elif count == 1: vgg.conv1_1.bias = param_jt
        elif count == 2: vgg.conv1_2.weight = param_jt
        elif count == 3: vgg.conv1_2.bias = param_jt
        elif count == 4: vgg.conv2_1.weight = param_jt
        elif count == 5: vgg.conv2_1.bias = param_jt
        elif count == 6: vgg.conv2_2.weight = param_jt
        elif count == 7: vgg.conv2_2.bias = param_jt
        elif count == 8: vgg.conv3_1.weight = param_jt
        elif count == 9: vgg.conv3_1.bias = param_jt
        elif count == 10: vgg.conv3_2.weight = param_jt
        elif count == 11: vgg.conv3_2.bias = param_jt
        elif count == 12: vgg.conv3_3.weight = param_jt
        elif count == 13: vgg.conv3_3.bias = param_jt
        elif count == 14: vgg.conv4_1.weight = param_jt
        elif count == 15: vgg.conv4_1.bias = param_jt
        elif count == 16: vgg.conv4_2.weight = param_jt
        elif count == 17: vgg.conv4_2.bias = param_jt
        elif count == 18: vgg.conv4_3.weight = param_jt
        elif count == 19: vgg.conv4_3.bias = param_jt
        count += 1