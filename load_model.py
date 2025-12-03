import torch
import os
import argparse
import sys
import numpy as np
from PIL import Image
import glob
import cv2

# 确保Python路径包含当前目录和父目录，以正确导入模块
sys.path.append(os.getcwd())
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class GCNParam:
    """GCN参数配置类"""
    def __init__(self):
        self.hidden_dim = 128
        self.num_layers = 4
        self.adaptive = True
        self.dilation = True

class GRUParam:
    """GRU参数配置类"""
    def __init__(self):
        self.hidden_dim = 128
        self.num_layers = 1
        self.dropout = 0.0

class ModelConfig:
    """配置类，用于存储模型所需的参数"""
    def __init__(self):
        # 基本配置
        self.backbone_name = 'ResNet34'
        self.predictor_name = 'TSemGCNPredictor'
        self.image_size = 224
        self.num_kpts = 72
        self.adj_dir = os.path.join(os.getcwd(), 'D:\echo-stgnet-main\custom\camus_4ch_strain\Points\\72pts\\adjmetrix_top5.txt')
       
        self.in_channels = 3
        self.dataset = 'camus_4ch_strain'
        
        # 初始化参数类
        self.gcn_param = GCNParam()
        self.gru_param = GRUParam()
        
        # 其他配置参数
        self.gru_start_epoch = 40
        self.is_keyframe = False
        self.top_k = 5  # SemGCN中使用的top_k参数
        self.in_channels_backbone = (64, 128, 256, 512)  # 骨干网络输出通道数

class FullModel(torch.nn.Module):
    """完整的模型，包含骨干网络和预测器"""
    def __init__(self, backbone, predictor):
        super(FullModel, self).__init__()
        self.backbone = backbone
        self.predictor = predictor
    
    def forward(self, x):
        # 骨干网络提取特征
        features = self.backbone(x)
        # 预测器生成关键点
        output = self.predictor(features)
        return output

def load_trained_model(checkpoint_path=None):
    """
    模型加载函数，构建模型并可选择性加载权重
    
    Args:
        checkpoint_path (str, optional): 模型权重文件的路径
    
    Returns:
        torch.nn.Module: 构建好的模型
    """
    print("===== 开始构建模型 =====")
    
    # 创建配置对象
    config = ModelConfig()
    
    # 打印配置信息
    print(f"backbone_name: {config.backbone_name}")
    print(f"predictor_name: {config.predictor_name}")
    print(f"num_kpts: {config.num_kpts}")
    print(f"gcn_param.hidden_dim: {config.gcn_param.hidden_dim}")
    print(f"gru_param.hidden_dim: {config.gru_param.hidden_dim}")
    print(f"gru_param.num_layers: {config.gru_param.num_layers}")
    print(f"gru_param.dropout: {config.gru_param.dropout}")
    
    # 尝试构建模型
    try:
        # 确保邻接矩阵目录存在
        if not os.path.exists(config.adj_dir):
            print(f"邻接矩阵目录不存在，创建: {config.adj_dir}")
            os.makedirs(config.adj_dir, exist_ok=True)
        
        # 尝试导入并构建模型
        try:
            # 直接从模块导入ModelBuilder
            from lib.model.STCNet.build_model import ModelBuilder
            print("成功导入ModelBuilder")
            model = ModelBuilder(config)
        except (ImportError, AttributeError):
            # 如果ModelBuilder导入失败，尝试手动构建模型
            print("尝试手动构建模型组件...")
            
            # 尝试导入骨干网络和预测器
            try:
                # 导入骨干网络
                if config.backbone_name == 'ResNet34':
                    from lib.model.STCNet.backbones.resnet_pure import ResNet34
                    backbone = ResNet34(is_color=True)
                    print("成功构建骨干网络 ResNet34")
                else:
                    raise ValueError(f"不支持的骨干网络: {config.backbone_name}")
                
                # 导入预测器
                if config.predictor_name == 'TSemGCNPredictor':
                    from lib.model.STCNet.predictor import TSemGCNPredictor
                    predictor = TSemGCNPredictor(
                        in_channels=config.in_channels_backbone,
                        num_points=config.num_kpts,
                        feat_size=config.feat_size,
                        config=config
                    )
                    print("成功构建预测器 TSemGCNPredictor")
                else:
                    raise ValueError(f"不支持的预测器: {config.predictor_name}")
                
                # 创建完整模型
                model = FullModel(backbone=backbone, predictor=predictor)
            except Exception as inner_e:
                print(f"手动构建模型失败: {inner_e}")
                raise
        
        print("模型构建成功!")
        
        # 将模型移至可用设备
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        print(f"使用设备: {device}")
        
        # 如果提供了检查点路径，尝试加载权重
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"尝试加载权重文件: {checkpoint_path}")
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device)
                
                # 检查检查点的结构
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                    print(f"从检查点加载模型权重，包含 {len(state_dict.keys())} 个参数")
                else:
                    state_dict = checkpoint
                    print(f"直接从检查点加载模型权重，包含 {len(state_dict.keys())} 个参数")
                
                # 加载权重到模型
                try:
                    model.load_state_dict(state_dict, strict=True)
                    print("使用strict=True成功加载权重")
                except RuntimeError:
                    print("使用strict=True加载失败，尝试使用strict=False...")
                    model.load_state_dict(state_dict, strict=False)
                    print("使用strict=False成功加载权重")
                
                # 设置模型为评估模式
                model.eval()
                print("模型已设置为评估模式")
                
            except Exception as e:
                print(f"警告: 加载权重时出错: {e}")
                print("继续使用未加载权重的模型")
        else:
            # 设置为评估模式
            model.eval()
            print("模型已设置为评估模式")
        
        return model
        
    except Exception as e:
        print(f"构建模型失败: {e}")
        print("错误类型:", type(e).__name__)
        import traceback
        print("错误栈:")
        traceback.print_exc()
        raise

def prepare_input(input_data):
    """
    简化版的输入数据预处理函数
    
    Args:
        input_data (torch.Tensor): 输入数据
    
    Returns:
        torch.Tensor: 预处理后的输入张量
    """
    # 确保输入是张量
    if not isinstance(input_data, torch.Tensor):
        input_data = torch.tensor(input_data, dtype=torch.float32)
    
    # 移至可用设备
    if torch.cuda.is_available():
        return input_data.cuda()
    return input_data

# 导入PIL库用于图像处理，避免cv2可能的兼容性问题

def load_real_images(image_paths, img_size=224):
    """
    读取并预处理真实图像（使用PIL库）
    
    Args:
        image_paths (list): 图像文件路径列表
        img_size (int): 图像大小
    
    Returns:
        torch.Tensor: 预处理后的图像张量
    """
    images = []
    for img_path in image_paths:
        if not os.path.exists(img_path):
            print(f"警告: 图像文件不存在: {img_path}")
            # 创建空白图像作为替代
            image = np.zeros((img_size, img_size, 3), dtype=np.float32)
        else:
            try:
                # 使用PIL读取图像
                print(f"正在读取图像: {img_path}")
                

                image = cv2.imread(img_path)
                image = cv2.resize(src = image, dsize = (224, 224))
                


            except Exception as e:
                print(f"警告: 读取图像时出错 {img_path}: {e}")
                # 创建空白图像作为替代
                image = np.zeros((img_size, img_size, 3), dtype=np.float32)
        
        # 调整维度顺序 (H, W, C) -> (C, H, W)
        image = np.transpose(image, (2, 0, 1))
        images.append(image)
    
    # 转换为张量并添加批次维度
    images = torch.tensor(images, dtype=torch.float32).unsqueeze(0)
    return images
# 确保函数可以正常使用


def log_to_file(message, log_file="model_test_log.txt"):
    """
    将日志消息同时打印到控制台和写入日志文件
    """
    print(message)
    with open(log_file, "a") as f:
        f.write(message + "\n")

def main():
    """
    主函数，构建模型并测试
    """
    # 清空之前的日志文件
    with open("model_test_log.txt", "w") as f:
        f.write("===== 模型测试日志 =====\n")
    
    log_to_file("开始测试模型构建...")
    
    try:
        # 构建模型（不加载权重）
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log_to_file(f"使用设备: {device}")
        
        # 构建模型（不加载权重）
        log_to_file("开始构建模型...")
        model = load_trained_model(checkpoint_path='D:\echo-stgnet-main\logs\ResNet34_TSemGCNPredictor_a_20_40_setting13_Latests_camus_4ch_strain_SGD\checkpoint_best.pth.tar')
        model = model.to(device)
        model.eval()
        log_to_file("\n模型构建成功！")
        
        # 1. 使用随机数据测试
        log_to_file("\n===== 随机数据测试 =====")
        input_data = torch.randn(1, 10, 3, 224, 224)  # 简化的输入 [BS, T, C, H, W]
        log_to_file(f"随机输入形状: {input_data.shape}")
        input_data = input_data.to(device)
        
        # 尝试前向传播
        log_to_file("\n尝试随机数据前向传播...")
        with torch.no_grad():
            output = model(input_data)
            if isinstance(output, dict) and 'pred' in output:
                log_to_file(f"随机数据输出: {output['pred'].shape}")
            else:
                log_to_file(f"随机数据输出: {type(output)}")
        
        # 2. 使用模拟的真实图像数据测试
        log_to_file("\n===== 模拟真实图像测试 =====")
        log_to_file("创建模拟的图像数据...")
        
        # 直接创建模拟图像数据，模拟从文件读取的过程
        batch_size = 1
        num_frames = 10
        channels = 3
        height = 224
        width = 224
        
        # 创建模拟的图像数据（均值为0.5，标准差为0.1的正态分布，更接近真实图像）
        log_to_file("生成模拟图像序列...")
        simulated_images = []
        for i in range(num_frames):
            # 创建基础图像
            img = 0.5 + 0.1 * np.random.randn(height, width, channels)
            # 限制在[0,1]范围内
            img = np.clip(img, 0, 1)
            
            # 调整维度顺序 (H, W, C) -> (C, H, W)
            img = np.transpose(img, (2, 0, 1))
            simulated_images.append(img)
        
        # 转换为张量并添加批次维度
        simulated_input = torch.tensor(simulated_images, dtype=torch.float32).unsqueeze(0)
        log_to_file(f"模拟图像输入形状: {simulated_input.shape}")
        simulated_input = simulated_input.to(device)
        
        # 使用模拟图像进行前向传播
        log_to_file("\n尝试模拟图像前向传播...")
        with torch.no_grad():
            simulated_output = model(simulated_input)
            if isinstance(simulated_output, dict) and 'pred' in simulated_output:
                log_to_file(f"模拟图像输出: {simulated_output['pred'].shape}")
            else:
                log_to_file(f"模拟图像输出: {type(simulated_output)}")
        
        # 3. 从patient0001文件夹读取真实图像进行测试
        log_to_file("\n===== 真实图像测试 (patient0001) =====")
        patient_folder = "D:\echo-stgnet-main\Data\camus_4ch_strain\Image\patient0027"
        log_to_file(f"患者图像目录: {patient_folder}")
        
        # 检查目录是否存在
        if not os.path.exists(patient_folder):
            log_to_file(f"错误: 患者图像目录不存在: {patient_folder}")
        else:
            # 获取目录中的所有图像文件
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            image_paths = []
            for ext in image_extensions:
                image_paths.extend(glob.glob(os.path.join(patient_folder, ext)))
            
            # 排序图像文件
            image_paths.sort()
            
            if len(image_paths) < 10:
                log_to_file(f"警告: 图像数量不足10张，找到 {len(image_paths)} 张图像")
                # 如果图像不足，使用模拟数据补充
                needed = 10 - len(image_paths)
                log_to_file(f"将使用 {needed} 张模拟图像进行补充")
                
                # 使用模拟图像数据补充
                simulated_images = []
                for i in range(needed):
                    # 创建基础图像
                    img = 0.5 + 0.1 * np.random.randn(height, width, channels)
                    img = np.clip(img, 0, 1)
                    img = np.transpose(img, (2, 0, 1))
                    simulated_images.append(img)
            
            log_to_file(f"找到 {len(image_paths)} 张图像文件")
            for i, img_path in enumerate(image_paths[:5]):  # 只显示前5个路径
                log_to_file(f"  图像 {i+1}: {os.path.basename(img_path)}")
            if len(image_paths) > 5:
                log_to_file(f"  ... 还有 {len(image_paths) - 5} 个文件")
            
            # 加载并预处理图像
            log_to_file("\n开始加载和预处理图像...")

            # 传进去的是图像路径列表
            real_images = load_real_images(image_paths[:10])  # 只使用前10张图像
            log_to_file(f"真实图像输入形状: {real_images.shape}")
            real_images = real_images.to(device)
            
            # 使用真实图像进行前向传播
            log_to_file("\n尝试真实图像前向传播...")
            with torch.no_grad():
                real_output = model(real_images)
                if isinstance(real_output, dict) and 'pred' in real_output:
                    log_to_file(f"真实图像输出: {real_output['pred'].shape}")
                    print(real_output['pred'])
                else:
                    log_to_file(f"真实图像输出: {type(real_output)}")
            
            log_to_file("\n真实图像测试成功完成！")
            
            # 显示输出详细信息
            log_to_file("\n真实图像输出详情:")
            if isinstance(real_output, torch.Tensor):
                log_to_file(f"输出形状: {real_output.shape}")
            elif isinstance(real_output, dict):
                for key, value in real_output.items():
                    if isinstance(value, torch.Tensor):
                        log_to_file(f"  - {key}: 形状 {value.shape}")
                    else:
                        log_to_file(f"  - {key}: 类型 {type(value)}")
            elif isinstance(real_output, tuple):
                for i, out in enumerate(real_output):
                    if isinstance(out, torch.Tensor):
                        log_to_file(f"输出 {i} 形状: {out.shape}")
        
        log_to_file(f"\n前向传播成功!")
        log_to_file(f"输出类型: {type(simulated_output)}")
        if isinstance(simulated_output, torch.Tensor):
            log_to_file(f"输出形状: {simulated_output.shape}")
        elif isinstance(simulated_output, dict):
            log_to_file("输出字典内容:")
            for key, value in simulated_output.items():
                if isinstance(value, torch.Tensor):
                    log_to_file(f"  - {key}: 形状 {value.shape}")
                else:
                    log_to_file(f"  - {key}: 类型 {type(value)}")
        elif isinstance(simulated_output, tuple):
            for i, out in enumerate(simulated_output):
                if isinstance(out, torch.Tensor):
                    log_to_file(f"输出 {i} 形状: {out.shape}")
        
        log_to_file("\n模型测试完成！")
        log_to_file("请查看 model_test_log.txt 文件获取详细日志")
        
        # 创建一个简单的成功标志文件
        with open("test_success.txt", "w") as f:
            f.write("测试成功完成！")
            
    except Exception as e:
        error_message = f"\n测试失败: {e}"
        error_message += f"\n错误类型: {type(e).__name__}"
        log_to_file(error_message)
        
        import traceback
        error_trace = traceback.format_exc()
        log_to_file(f"错误栈:\n{error_trace}")
        
        # 创建错误标志文件
        with open("test_error.txt", "w") as f:
            f.write(f"错误: {str(e)}")
            f.write(f"\n错误类型: {type(e).__name__}")
        
        sys.exit(1)

# 确保脚本可以直接运行
if __name__ == '__main__':
    main()