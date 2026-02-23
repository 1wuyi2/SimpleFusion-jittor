import jittor as jt
from args import Args as args
from train import load_data, train
from test_fusion import fusion

jt.flags.use_cuda = args.cuda_flag

def main():
    """主函数：训练+融合测试（适配Windows路径）"""
    train_data = load_data(args.path_ir, args.train_num)
    
   
    for w_ir in args.w_ir_list[0:3]: 
        for lam2_vi in args.lam2_vi_list[0:3]:
            for lam3_gram in args.lam3_gram_list[0:1]: 
                model_path = train(train_data, lam2_vi, w_ir, args.w_vi, lam3_gram)
                fusion(model_path)

if __name__ == '__main__':
  
    if __name__ == '__main__':
        main()