import os
import jittor as jt

class Args():
    img_flag = False 
    path_ir = r'/mnt/d/SimpleFusion/dataset/LLVIP/lwir'
    path_vi = r'/mnt/d/SimpleFusion/dataset/LLVIP/visible'

    cuda_flag = jt.has_cuda
    lr = 1e-4
    epochs = 25
    batch_size = 8
    vgg_model_dir = r'/mnt/d/SimpleFusion/model/VGG16'

    Height = 128
    Width = 128

 
    w_vi = 0.5
    w_ir_list = [0.1,0.5,1.0]
    lam2_vi_list = [ 0.5, 1.0]
    lam3_gram_list = [100, 200, 500]

    num = 128 


    save_dir = r'/mnt/d/SimpleFusion/model/NewNet'

    test_dir = r'/mnt/d/SimpleFusion/input_for_test/29_pairs_tno_vot_new/lwir'
    model_path = r'/mnt/d/SimpleFusion/model/NewNet/20240321105153/fina_.model'
    output_path_root = r'/mnt/d/SimpleFusion/output_for_test'


