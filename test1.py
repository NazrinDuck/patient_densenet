import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
from matplotlib import cm

# Mapping from numeric predictions to class labels
num_to_class = {0: 'AF', 1: 'N', 2: 'PAT'}

def dense_model(num_classes, feature_extract=False, use_pretrained=True):
    """
    Creates a DenseNet161 model with a custom classifier.

    Args:
        num_classes (int): Number of output classes (3 in this case: 'AF', 'N', 'PAT').
        feature_extract (bool): Whether to freeze feature extraction layers (False as per training).
        use_pretrained (bool): Whether to load pretrained weights (False since we load state_dict).

    Returns:
        model_ft: The configured DenseNet161 model.
    """
    model_ft = models.densenet161(pretrained=use_pretrained)
    if feature_extract:
        for param in model_ft.parameters():
            param.requires_grad = False
    num_ftrs = model_ft.classifier.in_features
    model_ft.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(num_ftrs, num_classes)
    )
    return model_ft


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
    pred_label = num_to_class[pred_class]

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
    Image.fromarray(superimposed_img).save('score_cam.png')

    return pred_label, avg_probs, probs_list

if __name__ == "__main__":
    image_path = './1153055.ecg.PNG'
    pth_files = [
        './pth_5/model-fold-0-best.pth',
        './pth_5/model-fold-1-best.pth',
        './pth_5/model-fold-2-best.pth',
        './pth_5/model-fold-3-best.pth',
        './pth_5/model-fold-4-best.pth'
    ]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    try:
        predicted_label, avg_probs, all_probs = predict_image(image_path, pth_files, device)

        fold_predictions = {}
        for idx, (probabilities, pth) in enumerate(zip(all_probs, pth_files)):
            fold_name = pth.split('/')[-1].replace('model-fold-', '').replace('-best.pth', '')
            predicted_class = np.argmax(probabilities)
            class_name = num_to_class[predicted_class]
            probabilities_dict = {num_to_class[i]: float(probabilities[i]) for i in range(len(probabilities))}
            fold_predictions[f"fold-{fold_name}"] = {
                'class_index': int(predicted_class),
                'class_name': class_name,
                'probabilities': probabilities_dict
            }

        print("\n=== 各折预测结果 ===")
        for fold_name, result in fold_predictions.items():
            print(f"{fold_name}:")
            print(f"  类索引: {result['class_index']}")
            print(f"  类名: {result['class_name']}")
            print(f"  概率: {result['probabilities']}\n")

        print(f"最终预测: {predicted_label}")
        print(f"平均概率: {avg_probs.round(4)}\n")

    except ValueError as e:
        print(f"错误: {e}")