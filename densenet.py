from matplotlib.lines import lineStyles
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image, ImageFilter
import pandas as pd
import numpy as np
import csv
import os
import io
import json
import uuid
import base64
from io import BytesIO
import matplotlib
import matplotlib.pyplot as plt
from flask import Flask, request, jsonify
from flask_cors import CORS
from tqdm import tqdm
import argparse
import json
import base64
from PIL import Image
import numpy as np
from flask import jsonify, request
from matplotlib import cm


matplotlib.use('Agg')  # Set non-GUI backend

# 类别映射
class_to_num = {'AF': 0, 'N': 1, 'PAT': 2}
num_to_class = {0: 'AF', 1: 'N', 2: 'PAT'}
DIAGNOSIS_MAPPING = {
    'AF': '房颤',
    'N': '正常',
    'PAT': '阵发性心动过速'
}

# 默认参数（process 和 resize 使用固定值）
DEFAULT_PROCESS_PARAMS = {
    "threshold": 128,
    "blur_radius": 2
}

DEFAULT_RESIZE_PARAMS = {
    "target_size": (299, 299),
    "fill_color": 255
}

def get_params_from_request(key):
    """从请求中获取参数，支持表单和 JSON 格式"""
    # 优先尝试从 JSON 请求体获取
    if request.is_json:
        json_data = request.get_json(silent=True) or {}
        return json_data.get(key, {})

    # 否则从表单数据获取
    form_value = request.form.get(key)
    if form_value:
        try:
            return json.loads(form_value)
        except json.JSONDecodeError:
            pass

    return {}


# 创建Flask应用
app = Flask(__name__)
CORS(app)  # 启用跨域请求支持

# 自定义测试数据集类 - 与debug_den.py完全一致
class TestData(torch.utils.data.Dataset):
    def __init__(self, csv_path, file_path, resize_height=299, resize_width=299, transform=None):
        """
        Args:
            csv_path (string): csv 文件路径
            file_path (string): 图像文件所在路径
        """
        
        # 需要调整后的照片尺寸
        self.resize_height = resize_height
        self.resize_width = resize_width

        self.file_path = file_path
        self.transform = transform
        self.to_tensor = transforms.ToTensor() # 将数据转换成tensor形式

        # 读取 csv 文件
        self.data_info = pd.read_csv(csv_path, header=None)  # header=None是去掉表头部分
        # 文件第一列包含图像文件名称
        self.image_arr = np.asarray(self.data_info.iloc[1:, 0])  # 从第二行开始一直读取到最后一行
        # 计算 length
        self.data_len = len(self.data_info.index) - 1
        
    def __getitem__(self, index):
        # 从 image_arr中得到索引对应的文件名
        single_image_name = self.image_arr[index]

        # 读取图像文件
        img_path = os.path.join(self.file_path, single_image_name) if self.file_path else single_image_name
        img_as_img = Image.open(img_path)
        
        # 应用转换 - 与debug_den.py完全一致
        if self.transform:
            img_as_tensor = self.transform(img_as_img)
        else:
            # 默认转换 - 使用debug_den.py中的简单转换
            transform = transforms.Compose([
                transforms.Resize((self.resize_height, self.resize_width)),
                transforms.ToTensor()
            ])
            img_as_tensor = transform(img_as_img)

        return img_as_tensor

    def __len__(self):
        return self.data_len

# 定义模型
def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False

def dense_model(num_classes, feature_extract=False, use_pretrained=True):
    model_ft = models.densenet161(pretrained=use_pretrained)
    set_parameter_requires_grad(model_ft, feature_extract)
    num_ftrs = model_ft.classifier.in_features
    model_ft.classifier = nn.Sequential(
        nn.Dropout(p=0.5),  # Add dropout with 50% probability
        nn.Linear(num_ftrs, num_classes)
    )
    return model_ft

def get_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'

def create_temp_csv(image_path, output_csv_path='temp_images.csv'):
    """创建临时CSV文件存储图像路径"""
    with open(output_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['image'])
        writer.writerow([image_path])
    return output_csv_path

# 预处理图像函数
def preprocess_image(image_bytes, crop_params, process_params, resize_params):
    # 打开图像
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    
    # 1. 裁剪图像 - 使用前端传入的参数
    left = int(crop_params.get('left', 0))
    top = int(crop_params.get('top', 0))
    width = int(crop_params.get('width', 299))
    height = int(crop_params.get('height', 299))
    
    # 执行裁剪
    cropped_image = image.crop((left, top, left + width, top + height))
    
    # 确保调整大小到299x299，即使前端已经传入了299x299的裁剪区域，为了兼容性也执行此步骤
    resized_image = cropped_image.resize((299, 299), Image.BICUBIC)
    
    # 直接将图像转为tensor，不进行归一化，与debug_den.py的处理一致
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    final_image = resized_image.convert("RGB")
    
    return transform(final_image).unsqueeze(0), final_image


def crop_image(img, crop_params):
    """使用前端传入的 crop_params 裁剪图像"""
    left = int(crop_params.get('left', 0))
    top = int(crop_params.get('top', 0))
    width = 1064
    height = 245

    right = left + width
    bottom = top + height
    return img.crop((left, top, right, bottom))


def remove_grid(img, params):
    """使用固定默认的 process_params"""
    threshold = params.get("threshold", DEFAULT_PROCESS_PARAMS["threshold"])
    blur_radius = params.get("blur_radius", DEFAULT_PROCESS_PARAMS["blur_radius"])

    # 灰度转换
    gray = img.convert("L")

    # 均值滤波
    filtered = gray.filter(ImageFilter.BoxBlur(blur_radius))

    # 阈值分割
    arr = np.array(filtered)
    binary = np.where(arr > threshold, 255, 0).astype(np.uint8)
    return Image.fromarray(binary)


def resize_image(img, params):
    """使用固定默认的 resize_params"""
    target_size = params.get("target_size", DEFAULT_RESIZE_PARAMS["target_size"])
    fill_color = params.get("fill_color", DEFAULT_RESIZE_PARAMS["fill_color"])

    # 计算缩放比例
    ratio = min(
        target_size[0] / img.width,
        target_size[1] / img.height
    )
    new_size = (int(img.width * ratio), int(img.height * ratio))

    # 缩放图像
    resized = img.resize(new_size, resample=Image.BICUBIC)

    # 创建画布并居中放置
    canvas = Image.new("L", target_size, fill_color)
    position = (
        (target_size[0] - new_size[0]) // 2,
        (target_size[1] - new_size[1]) // 2
    )
    canvas.paste(resized, position)
    return canvas


def process_pipeline(
        image_path,
        output_path,
        crop_params={},
        process_params={},
        resize_params={}
):
    """完整的图像处理流水线（使用前端传入的 crop_params，其他参数固定默认值）"""
    try:
        # 读取原始图片
        img = Image.open(image_path)

        # 1. 裁剪图像（使用前端传入的 crop_params）
        img = crop_image(img, crop_params)

        # 2. 去除网格线（使用固定默认的 process_params）
        img = remove_grid(img, process_params)

        # 3. 调整尺寸（使用固定默认的 resize_params）
        img = resize_image(img, resize_params)

        # 4. 转换为 RGB 格式
        img = img.convert("RGB")

        # 保存处理后的图片
        img.save(output_path)
        return True
    except Exception as e:
        print(f"处理 {image_path} 失败: {str(e)}")
        return False

def predict_image(image_path, pth_files, device='cuda' if torch.cuda.is_available() else 'cpu'):
        # 定义图像预处理
    transform = transforms.Compose([
        transforms.Resize(340),
        transforms.CenterCrop(299),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 加载图像
    try:
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        raise ValueError(f"无法加载图像: {e}")

    img_tensor = transform(img).unsqueeze(0).to(device)

    # 加载模型
    models_list = []
    for pth in pth_files:
        try:
            model = dense_model(num_classes=3, use_pretrained=False).to(device)
            state_dict = torch.load(pth, map_location=device)
            model.load_state_dict(state_dict)
            model.eval()
            models_list.append(model)
        except Exception as e:
            raise ValueError(f"无法加载模型: {e}")

    # 预测
    probs_list = []
    with torch.no_grad():
        for model in models_list:
            outputs = model(img_tensor)
            probs = nn.functional.softmax(outputs, dim=1).cpu().numpy()[0]
            probs_list.append(probs)

    avg_probs = np.mean(probs_list, axis=0)
    pred_class = np.argmax(avg_probs)


    # 生成 Score-CAM
    target_layer = models_list[0].features.denseblock4.denselayer16.conv2
    score_cam = ScoreCAM(models_list[0], target_layer)
    cam = score_cam(img_tensor, class_idx=pred_class)

    # 处理 CAM 数据
    cam = cam.cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)  # 归一化到 [0, 1]
    cam = np.uint8(255 * cam)
    cam = Image.fromarray(cam).resize((img.size[0], img.size[1]), Image.BILINEAR)
    cam = np.array(cam)

    # 应用颜色映射
    heatmap = cm.jet(cam)[:, :, :3]  # 获取 RGB 通道

    # 将 PIL 图像转换为 NumPy 数组
    img_np = np.array(img)

    # 确保 heatmap 与 img_np 形状一致
    heatmap = (heatmap * 255).astype(np.uint8)

    # 叠加图像
    alpha = 0.5
    superimposed_img = (alpha * img_np + (1 - alpha) * heatmap).astype(np.uint8)

    # 保存叠加后的图像

    heapmap_dir = "./heatmap_pic/"
    os.makedirs(heapmap_dir, exist_ok=True)
    heapmap_filename = f"heatmap_{uuid.uuid4().hex}.png"
    heatmap_path = os.path.join(heapmap_dir, heapmap_filename)

    Image.fromarray(superimposed_img).save(heatmap_path)

    return avg_probs, probs_list, heatmap_path
    '''
    transform = transforms.Compose([
        transforms.Resize(340),
        transforms.CenterCrop(299),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    try:
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        raise ValueError(f"Failed to load image: {e}")

    img_tensor = transform(img).unsqueeze(0).to(device)

    models_list = []
    for pth in pth_files:
        try:
            model = dense_model(num_classes=3, use_pretrained=False).to(device)
            state_dict = torch.load(pth, map_location=device)
            model.load_state_dict(state_dict)
            model.eval()
            models_list.append(model)
        except Exception as e:
            raise ValueError(f"Failed to load model: {e}")

    probs_list = []
    with torch.no_grad():
        for model in models_list:
            outputs = model(img_tensor)
            probs = nn.functional.softmax(outputs, dim=1).cpu().numpy()[0]
            probs_list.append(probs)

    avg_probs = np.mean(probs_list, axis=0)

    avg_probs = np.mean(probs_list, axis=0)

    # 新增：提取预测标签的置信度

    return avg_probs, probs_list# 返回每个模型的原始概率列表
    '''

# 创建GradCAM类
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.hooks = []
        self.gradients = None
        self.activations = None
        self._register_hooks()
        
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach().clone()
            
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach().clone()
            
        # 注册钩子
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
        
    def __call__(self, x):
        x_clone = x.clone().detach().requires_grad_(True)
        # 前向传播
        model_output = self.model(x_clone)
        pred_class = model_output.argmax(dim=1)
        
        # 反向传播
        self.model.zero_grad()
        one_hot = torch.zeros_like(model_output)
        one_hot[0, pred_class] = 1
        model_output.backward(gradient=one_hot)
        
        # 计算权重和CAM
        weights = torch.mean(self.gradients, dim=(2, 3))
        cam = torch.sum(weights.unsqueeze(-1).unsqueeze(-1) * self.activations, dim=1)
        
        # 激活和标准化
        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        # 调整大小到输入图像尺寸
        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(0),
            size=x.shape[2:],
            mode='bilinear',
            align_corners=False
        )[0, 0].cpu().numpy()
        
        return cam

# 全局变量
models_dict = {}
device = get_device()
model_dir = './pth_5'  # 默认模型目录
k_folds = 5  # 默认折数

pth_files = [
        './pth_5/model-fold-0-best.pth',
        './pth_5/model-fold-1-best.pth',
        './pth_5/model-fold-2-best.pth',
        './pth_5/model-fold-3-best.pth',
        './pth_5/model-fold-4-best.pth'
    ]

# 加载所有模型函数
def load_all_models(model_directory, num_folds):
    """加载所有K折模型并存储在字典中"""
    global models_dict
    
    print(f"开始加载 {num_folds} 个模型从 {model_directory}")
    
    # 清空现有模型
    models_dict = {}
    
    for fold in range(num_folds):
        # 初始化模型
        model = dense_model(len(class_to_num)).to(device)
        
        # 加载模型权重
        model_path = os.path.join(model_directory, f'model-fold-{fold}-best.pth')
        
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()  # 设置为评估模式
            models_dict[f'fold_{fold}'] = model
            print(f"已加载模型: fold_{fold}")
        except Exception as e:
            print(f"无法加载模型 {model_path}: {e}")
    
    print(f"共加载了 {len(models_dict)} 个模型")
    return len(models_dict) > 0

# 保存预测后的图像路径，用于健康检查
temp_image_path = "temp_prediction.jpg"

# Score-CAM implementation
class ScoreCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.hook_handles = []
        self.hook_handles.append(target_layer.register_forward_hook(self.save_activations))

    def save_activations(self, module, input, output):
        self.activations = output

    def __call__(self, x, class_idx=None):
        self.model.eval()
        output = self.model(x)
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()

        # Get activations
        activations = self.activations

        # Compute weights using the score
        cam = torch.zeros(activations.shape[2:], dtype=torch.float32).to(x.device)
        with torch.no_grad():
            for i in range(activations.shape[1]):
                # Get the activation map for channel i
                activation_map = activations[:, i:i+1, :, :]
                upsampled = nn.functional.interpolate(activation_map, size=x.shape[2:], mode='bilinear', align_corners=False)
                # Forward pass with masked input
                masked_input = x * upsampled
                score = self.model(masked_input)[:, class_idx].item()
                cam += score * activation_map.squeeze()

        cam = nn.functional.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam

    def __del__(self):
        for handle in self.hook_handles:
            handle.remove()



@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    img_bytes = file.read()

    # 获取前端传入的 crop_params
    crop_params = get_params_from_request('crop_params') or {}

    # 保存原始图片到 ./pic/
    save_dir = "./pic/"
    os.makedirs(save_dir, exist_ok=True)
    original_filename = f"{uuid.uuid4().hex}.png"
    original_path = os.path.join(save_dir, original_filename)
    with open(original_path, 'wb') as f:
        f.write(img_bytes)

    # 生成处理后的图片路径
    processed_dir = "./processed_pic/"
    os.makedirs(processed_dir, exist_ok=True)
    processed_filename = f"processed_{uuid.uuid4().hex}.png"
    processed_path = os.path.join(processed_dir, processed_filename)

    # 调用处理流水线，传入参数
    success= process_pipeline(
        image_path=original_path,
        output_path=processed_path,
        crop_params=crop_params,
        process_params=DEFAULT_PROCESS_PARAMS,  # 固定使用默认值
        resize_params=DEFAULT_RESIZE_PARAMS  # 固定使用默认值
    )

    if not success:
        return jsonify({'error': '图片处理失败'}), 500


    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        avg_probs, all_probs, heatmap_path = predict_image(processed_path, pth_files, device)

        # 创建符合要求的预测结果字典
        fold_predictions = {}
        for idx, (probabilities, pth) in enumerate(zip(all_probs, pth_files)):
            fold_name = pth.split('/')[-1].replace('model-fold-', '').replace('-best.pth', '')

            predicted_class = np.argmax(probabilities)
            class_name = num_to_class[predicted_class]

            probabilities_dict = {
                num_to_class[i]: float(probabilities[i])
                for i in range(len(probabilities))
            }

            fold_predictions[f"fold-{fold_name}"] = {
                'class_index': int(predicted_class),
                'class_name': class_name,
                'probabilities': probabilities_dict
            }


        # 保存处理后的图像以供显示
        #buffer_processed = BytesIO()
        # processed_filename.save(buffer_processed, format='png')
        #buffer_processed.seek(0)
        #processed_base64 = base64.b64encode(buffer_processed.getvalue()).decode('utf-8')
        with open(processed_path, "rb") as f:
            processed_b64img = base64.b64encode(f.read()).decode()

        with open(heatmap_path, "rb") as f:
            heatmap_b64img = base64.b64encode(f.read()).decode()


        # 为健康检查保存一个临时图像
        # processed_image.save(temp_image_path)

        confidences = {num_to_class[i]: float(avg_probs[i]) for i in range(len(avg_probs))}
        # 准备响应
        return jsonify({
            'confidences': confidences,
            'heatmap_b64image': heatmap_b64img,
            'processed_b64image': processed_b64img,
            'fold_predictions': fold_predictions
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/load_models', methods=['GET'])
def load_models_endpoint():
    """加载模型的端点"""
    global model_dir, k_folds
    
    # 获取请求参数
    model_directory = request.args.get('model_dir', model_dir)
    num_folds = int(request.args.get('folds', k_folds))
    
    # 更新全局变量
    model_dir = model_directory
    k_folds = num_folds
    
    # 加载模型
    success = load_all_models(model_directory, num_folds)
    
    if success:
        return jsonify({
            'status': 'success',
            'message': f'成功加载了 {len(models_dict)} 个模型',
            'model_dir': model_directory,
            'folds': num_folds
        })
    else:
        return jsonify({
            'status': 'error',
            'message': '加载模型失败',
            'model_dir': model_directory,
            'folds': num_folds
        }), 500

@app.route('/health', methods=['GET', 'POST'])
def health_check():
    """健康检查端点，使用原始的预测功能"""
    if request.method == 'GET':
        # 简单的健康检查
        return jsonify({
            'status': 'healthy',
            'models_loaded': len(models_dict),
            'device': device
        })
    
    # POST请求执行预测测试
    parser = argparse.ArgumentParser(description='ECG分类')
    
    # 如果有上传文件
    if 'file' in request.files:
        file = request.files['file']
        img_bytes = file.read()
        
        # 保存临时文件
        temp_file_path = "temp_test_image.jpg"
        with open(temp_file_path, 'wb') as f:
            f.write(img_bytes)
            
        image_path = temp_file_path
    else:
        # 使用之前保存的预测图像或指定图像
        image_path = request.form.get('image', temp_image_path)
    
    # 检查文件是否存在
    if not os.path.exists(image_path):
        return jsonify({
            'status': 'error',
            'message': f'图像文件不存在: {image_path}'
        }), 404
    
    # 使用原始的predict_with_all_folds函数
    results = predict_with_all_folds(
        image_path, 
        model_dir,
        k_folds=k_folds,
        img_base_path=''
    )
    
    # 返回结果
    return jsonify({
        'status': 'success',
        'test_results': results
    })

def predict_with_all_folds(image_path, model_dir, n_classes=3, k_folds=5, img_base_path=''):
    """使用所有fold模型进行预测并显示每个模型的结果"""
    # 创建临时CSV
    csv_path = create_temp_csv(image_path)
    
    # 设置设备
    device = get_device()
    print(f"使用设备: {device}")
    
    # 初始化测试数据加载器
    testloader = torch.utils.data.DataLoader(
        TestData(csv_path, img_base_path),
        batch_size=1, num_workers=0
    )
    
    # 初始化模型
    model = dense_model(n_classes).to(device)
    
    # 保存每个fold的预测结果
    fold_predictions = {}
    
    # 遍历每个fold进行预测
    for fold in range(k_folds):
        # 加载模型权重
        model_path = os.path.join(model_dir, f'model-fold-{fold}-best.pth')
        
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
        except Exception as e:
            print(f"无法加载模型 {model_path}: {e}")
            continue
            
        model.eval()
        
        # 当前fold的预测
        predictions = []
        
        for imgs in tqdm(testloader, desc=f"Fold {fold} 预测中"):
            with torch.no_grad():
                logits = model(imgs.to(device))
                # 获取预测概率
                probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()[0]
                # 获取预测类别
                pred_class = logits.argmax(dim=1).cpu().numpy()[0]
            
            predictions.append({
                'class_index': int(pred_class),
                'class_name': num_to_class[int(pred_class)],
                'probabilities': {num_to_class[i]: float(probs[i]) for i in range(len(probs))}
            })
        
        fold_predictions[f'fold_{fold}'] = predictions[0]  # 只有一张图片，所以取第一个
    
    # 集成结果（采用多数投票）
    votes = [fold_predictions[f'fold_{i}']['class_index'] for i in range(k_folds) if f'fold_{i}' in fold_predictions]
    if votes:
        most_common = max(set(votes), key=votes.count)
        
        # 计算总体概率（平均每个fold的概率）
        avg_probs = {
            'AF': sum(fold_predictions[f'fold_{i}']['probabilities']['AF'] for i in range(k_folds) if f'fold_{i}' in fold_predictions) / len(fold_predictions),
            'N': sum(fold_predictions[f'fold_{i}']['probabilities']['N'] for i in range(k_folds) if f'fold_{i}' in fold_predictions) / len(fold_predictions),
            'PAT': sum(fold_predictions[f'fold_{i}']['probabilities']['PAT'] for i in range(k_folds) if f'fold_{i}' in fold_predictions) / len(fold_predictions)
        }
        
        # 集成结果
        ensemble_result = {
            'class_index': most_common,
            'class_name': num_to_class[most_common],
            'avg_probabilities': avg_probs
        }
    else:
        ensemble_result = {
            'error': '没有成功加载任何模型'
        }
    
    # 删除临时CSV
    if os.path.exists(csv_path):
        os.remove(csv_path)
        
    return {
        'image_path': image_path,
        'fold_predictions': fold_predictions,
        'ensemble_result': ensemble_result
    }

def print_prediction_results(results):
    """美观地打印预测结果"""
    print("\n" + "="*50)
    print(f"图像: {results['image_path']}")
    print("="*50)
    
    print("\n各个模型预测结果:")
    print("-"*50)
    for fold, prediction in results['fold_predictions'].items():
        print(f"Fold {fold.split('_')[1]}: {prediction['class_name']} ({prediction['class_index']})")
        print("  概率分布:")
        for class_name, prob in prediction['probabilities'].items():
            print(f"    {class_name}: {prob:.4f} ({prob*100:.2f}%)")
        print()
    
    print("\n集成预测结果:")
    print("-"*50)
    print(f"最终分类: {results['ensemble_result']['class_name']} ({results['ensemble_result']['class_index']})")
    print("平均概率分布:")
    for class_name, prob in results['ensemble_result']['avg_probabilities'].items():
        print(f"  {class_name}: {prob:.4f} ({prob*100:.2f}%)")


@app.route('/convert_image', methods=['POST'])
def convert_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    txt_bytes = file.read()


    tmp_path = "./tmp.txt"
    f = open(tmp_path, 'wb')
    f.write(txt_bytes)
    f = open(tmp_path, 'rb')
    f.__next__()
    f.__next__()
    names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    data = pd.read_table(f, names=names, delim_whitespace=True)

    convert_dir = "./convert_pic/"
    os.makedirs(convert_dir, exist_ok=True)
    convert_filename = f"convert_{uuid.uuid4().hex}.png"
    convert_path = os.path.join(convert_dir, convert_filename)

    fig, axes = plt.subplots(len(names), 1, figsize=(30, 30), dpi=200, facecolor="w", sharex=True, sharey=False)
    plt.xlabel("Time (samples)")
    #plt.title("Raw ECG Waveform")
    #plt.figure(figsize=(10, 8))

    for i, ax in enumerate(axes.flatten()):
        #plt.yticks(np.arange(-1000, 1000, 500))
        sub_data = data[names[i]]
        ax.grid()
        ax.plot(sub_data.index, sub_data)
        ax.set_title(names[i])

    fig.subplots_adjust(wspace=0.2, hspace=0.8)

    plt.savefig(convert_path, bbox_inches='tight')

    with open(convert_path, "rb") as f:
        convert_b64img = base64.b64encode(f.read()).decode()

    '''
    idx = 1
    for name in names[-6:]:
        print(name)
        sub_data = data[name]
        plt.subplot(6, 1, idx)
        #plt.grid(False)
        #plt.axis(False)

        plt.xticks(np.arange(0, 10000, 2000))
        plt.plot(sub_data.index, sub_data)
        idx += 1
    #plt.show()

    plt.plot(sub_data.index, # x轴数据
         sub_data.article_reading_cnts, # y轴数据
         linestyle = '-', # 折线类型
         linewidth = 2, # 折线宽度
         color = 'steelblue', # 折线颜色
         marker = 'o', # 点的形状
         markersize = 6, # 点的大小
         markeredgecolor='black', # 点的边框色
         markerfacecolor='brown') # 点的填充色
    '''
    return jsonify({
        'convert_b64image': convert_b64img,
    })



def main():
    parser = argparse.ArgumentParser(description='ECG分类')
    parser.add_argument('--image', type=str, help='输入图像路径')
    parser.add_argument('--model_dir', type=str, default='./pth_5', help='模型文件夹路径')
    parser.add_argument('--img_base_path', type=str, default='', help='图像基础路径（如果图像路径是相对路径）')
    parser.add_argument('--folds', type=int, default=9, help='模型折数')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='服务器主机')
    parser.add_argument('--port', type=int, default=8000, help='服务器端口')
    
    args = parser.parse_args()
    
    # 更新全局变量
    global model_dir, k_folds
    model_dir = args.model_dir
    k_folds = args.folds
    
    # 如果提供了图像路径，则执行预测
    if args.image:
        # 预测
        results = predict_with_all_folds(
            args.image, 
            args.model_dir,
            k_folds=args.folds,
            img_base_path=args.img_base_path
        )
        
        # 打印结果
        print_prediction_results(results)
    else:
        # 否则，启动Flask服务器
        print(f"加载模型从 {model_dir}，共 {k_folds} 折")
        load_all_models(model_dir, k_folds)
        print(f"启动服务器在 {args.host}:{args.port}")
        app.run(host=args.host, port=args.port)

if __name__ == "__main__":
    main()
