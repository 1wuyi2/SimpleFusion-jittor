import os
import time
import jittor as jt
import jittor.nn as nn
import numpy as np
from tqdm import tqdm
from args import Args as args
from net import great_NET, Vgg16
import utils

jt.flags.use_cuda = args.cuda_flag

class FusionLoss(nn.Module):
    def __init__(self, vgg_model):
        super().__init__()
        self.vgg = vgg_model
        self.mse = nn.MSELoss()

    def execute(self, output, img_ir, img_vi, w_ir, lam2_vi, lam3_gram):
 
        loss_decom = self.mse(output['Lx'] * output['Rx'], img_ir) + self.mse(output['Ly'] * output['Ry'], img_vi)
  
        loss_ir = w_ir * self.mse(output['f'], img_ir)

        vi_feat = self.vgg(output['f'])
        vi_gt_feat = self.vgg(img_vi)
        loss_vi = lam2_vi * self.mse(vi_feat[0], vi_gt_feat[0])
  
        gram_f = utils.gram_matrix(vi_feat[1])
        gram_gt = utils.gram_matrix(vi_gt_feat[1])
        loss_gram = lam3_gram * self.mse(gram_f, gram_gt)
   
        total_loss = loss_decom + loss_ir + loss_vi + loss_gram
        return total_loss

def train(train_data=None, lam2_vi=None, w_ir=None, w_vi=None, lam3_gram=None):

    gpu_count = len(jt.flags.cuda_archs) if jt.has_cuda else 0
    print("=== Jittor CUDA 配置 ===")
    print(f"Jittor 版本: {jt.__version__}")
    print(f"CUDA 可用: {jt.has_cuda}")
    print(f"当前启用 CUDA: {jt.flags.use_cuda}")
    print(f"GPU 设备数: {gpu_count}")
    print("========================")


    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d%H%M%S", time.localtime())
    save_dir = os.path.join(save_dir, timestamp)
    os.makedirs(save_dir, exist_ok=True)


    if train_data is None:
        ir_paths, _ = utils.list_images(args.path_ir)
        vi_paths, _ = utils.list_images(args.path_vi)
        assert len(ir_paths) == len(vi_paths), "红外和可见光图像数量不匹配！"
        ir_paths.sort()
        vi_paths.sort()
        train_ir_paths, batches = utils.load_dataset(ir_paths, args.batch_size)
        train_vi_paths, _ = utils.load_dataset(vi_paths, args.batch_size)
    else:
        train_ir_paths, train_vi_paths = train_data
        batches = len(train_ir_paths) // args.batch_size


    in_channels = 3 if args.img_flag else 1
    model = great_NET(in_channels, args.num)
    vgg_model = Vgg16()

    utils.init_vgg16(vgg_model, args.vgg_model_dir)
 
    vgg_model.eval()

   
    optimizer = jt.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = FusionLoss(vgg_model)


    model.train()
    best_loss = float('inf')
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        pbar = tqdm(enumerate(zip(train_ir_paths, train_vi_paths)), total=batches, desc=f"Epoch {epoch+1}/{args.epochs}")
        for idx, (ir_path, vi_path) in pbar:
         
            img_ir = utils.get_train_images(ir_path, args.Height, args.Width, args.img_flag)
            img_vi = utils.get_train_images(vi_path, args.Height, args.Width, args.img_flag)
            
          
            assert img_ir.shape == img_vi.shape, f"Batch {idx} 图像尺寸不匹配：红外{img_ir.shape}，可见光{img_vi.shape}"

          
            output = model(img_ir, img_vi)
      
            w_ir = w_ir if w_ir is not None else args.w_ir_list[0]
            lam2_vi = lam2_vi if lam2_vi is not None else args.lam2_vi_list[0]
            lam3_gram = lam3_gram if lam3_gram is not None else args.lam3_gram_list[0]
         
          
            print("=== 调试：output['f'] 信息 ===")
            print("类型：", type(output['f']))  
            print("维度：", output['f'].shape if isinstance(output['f'], jt.Var) else "非张量")
            assert isinstance(output['f'], jt.Var), f"output['f'] 不是Jittor Var！当前类型：{type(output['f'])}"
            assert len(output['f'].shape) == 4, f"output['f'] 维度错误！需4维，实际：{output['f'].shape}"         
            loss = loss_fn(output, img_ir, img_vi, w_ir, lam2_vi, lam3_gram)

      
            optimizer.backward(loss) 
            optimizer.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            pbar.set_postfix({"Batch Loss": loss.item(), "Avg Loss": epoch_loss/(idx+1)})

      
        epoch_avg_loss = epoch_loss / batches
        print(f"Epoch {epoch+1} 平均损失：{epoch_avg_loss:.6f}")
        model_path = os.path.join(save_dir, f"epoch_{epoch+1}.model")
        jt.save(model.state_dict(), model_path)

        
        if epoch_avg_loss < best_loss:
            best_loss = epoch_avg_loss
            best_model_path = os.path.join(save_dir, "fina_.model")
            jt.save(model.state_dict(), best_model_path)
            print(f"保存最优模型到：{best_model_path}")

    print("训练完成！最优模型路径：", best_model_path)
    return best_model_path


def load_data(path_ir, num_imgs=None):
    """加载训练数据（供main.py调用）"""
    ir_paths, _ = utils.list_images(path_ir)
    vi_paths, _ = utils.list_images(args.path_vi)
    assert len(ir_paths) == len(vi_paths), "红外和可见光图像数量不匹配！"
    ir_paths.sort()
    vi_paths.sort()
    if num_imgs is not None:
        ir_paths = ir_paths[:num_imgs]
        vi_paths = vi_paths[:num_imgs]
    train_ir_paths, _ = utils.load_dataset(ir_paths, args.batch_size)
    train_vi_paths, _ = utils.load_dataset(vi_paths, args.batch_size)
    return (train_ir_paths, train_vi_paths)

if __name__ == "__main__":

    vgg_path = os.path.join(args.vgg_model_dir, "vgg16.pth")
    if not os.path.exists(vgg_path):
        os.makedirs(args.vgg_model_dir, exist_ok=True)
        print("正在下载VGG16权重...")
        os.system(f"wget https://download.pytorch.org/models/vgg16-397923af.pth -O {vgg_path}")
    
    # 启动训练
    train()