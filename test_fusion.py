import os
import re
import jittor as jt
import numpy as np
from tqdm import tqdm
from net import great_NET
from args import Args as args
import utils

jt.flags.use_cuda = args.cuda_flag 

def extract_first_14_digits(input_string):
    """提取模型路径中的时间戳（用于输出目录命名）"""
    pattern = r'\d{14}'
    match = re.search(pattern, input_string)
    return match.group() if match else "fusion_results"

def load_model(path, in_channels, num):
    from net import great_NET
    model = great_NET(in_channels, num)
    import os
    if os.path.exists(path):
        model.load_state_dict(jt.load(path))
        print(f"成功加载模型：{path}")
    else:
        print(f"模型文件 {path} 不存在，使用随机初始化模型测试！")
    model.eval()
    return model

def run(ir_path, vi_path, model, img_flag, output_dir, img_name):
    from args import Args as args

    img_ir = utils.get_train_images(ir_path, args.Height, args.Width, img_flag)
    img_vi = utils.get_train_images(vi_path, args.Height, args.Width, img_flag)
    

    assert img_ir.shape == img_vi.shape, f"图像尺寸不匹配：红外{img_ir.shape}，可见光{img_vi.shape}"
    
 
    output = model(img_ir, img_vi)
 
    os.makedirs(output_dir, exist_ok=True)
    
    out_path = os.path.join(output_dir, img_name + '.png')
    utils.save_image(output['f'], out_path)
    print(f"保存融合图像到：{out_path}")

def fusion(model_path):
    """批量融合测试（适配Windows路径）"""

    test_ir_paths, img_names = utils.list_images(args.test_dir)
    in_channels = 3 if args.img_flag else 1

    time_str = extract_first_14_digits(model_path)
    output_dir = os.path.join(args.output_path_root, time_str)
    os.makedirs(output_dir, exist_ok=True)

  
    model = load_model(model_path, in_channels, args.num)


    pbar = tqdm(zip(test_ir_paths, img_names), desc="Fusing images", total=len(test_ir_paths))
    for ir_path, img_name in pbar:
   
        vi_path = ir_path.replace('lwir', 'visible')
        if 'IR' in vi_path:
            vi_path = vi_path.replace('IR', 'VIS')
     
        if not os.path.exists(vi_path):
            pbar.write(f"Warning: Visible image {vi_path} not found, skip!")
            continue
     
        run(ir_path, vi_path, model, args.img_flag, output_dir, img_name)

    print(f"Fusion finished! Results saved to: {output_dir}")

if __name__ == '__main__':
  
    fusion(args.model_path)