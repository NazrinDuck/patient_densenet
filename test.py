import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np


# Define the model architecture (must match the training setup)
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
    # During training, feature_extract was False, so no layers were frozen
    if feature_extract:
        for param in model_ft.parameters():
            param.requires_grad = False
    num_ftrs = model_ft.classifier.in_features
    # Replace the classifier with the same architecture used during training
    model_ft.classifier = nn.Sequential(
        nn.Dropout(p=0.5),  # 50% dropout as per training
        nn.Linear(num_ftrs, num_classes)
    )
    return model_ft


# Mapping from numeric predictions to class labels
num_to_class = {0: 'AF', 1: 'N', 2: 'PAT'}


def predict_image(image_path, pth_files, device='cuda' if torch.cuda.is_available() else 'cpu'):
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
    pred_class = np.argmax(avg_probs)
    pred_label = num_to_class[pred_class]

    return pred_label, avg_probs, probs_list  # 返回每个模型的原始概率列表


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
    print(f"Using device: {device}")

    try:
        predicted_label, avg_probs, all_probs = predict_image(image_path, pth_files, device)

        # 创建符合要求的预测结果字典
        fold_predictions = {}
        for idx, (probabilities, pth) in enumerate(zip(all_probs, pth_files)):
            # 提取fold名称（假设路径格式为model-fold-0-best.pth）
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

        # 打印所有fold的预测结果
        print("\n=== Fold Predictions ===")
        for fold_name, result in fold_predictions.items():
            print(f"{fold_name}:")
            print(f"  Class Index: {result['class_index']}")
            print(f"  Class Name: {result['class_name']}")
            print(f"  Probabilities: {result['probabilities']}\n")

        # 打印最终聚合结果
        print(f"Final Prediction: {predicted_label}")
        print(f"Average Probabilities: {avg_probs.round(4)}\n")

    except ValueError as e:
        print(f"Error: {e}")