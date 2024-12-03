# https://huggingface.co/saltacc/anime-ai-detect/tree/main

import os
import json
from PIL import Image
import torch

# Load model directly
from transformers import pipeline, AutoImageProcessor, AutoModelForImageClassification

# 1. 설정
# 이미지가 저장된 최상위 폴더 경로
image_folder = r"path_to_image_folder"  # 폴더 경로를 수정하세요.
output_file = "predictions_result.json"  # 결과를 저장할 JSON 파일 이름

# GPU 사용 여부 확인
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. 모델과 프로세서 로드
use_pipeline = True  # True면 pipeline 사용, False면 직접 모델과 프로세서 사용

if use_pipeline:
    # Pipeline 로드
    pipe = pipeline("image-classification", model="saltacc/anime-ai-detect", device=0 if torch.cuda.is_available() else -1)
else:
    # 모델과 프로세서 로드
    processor = AutoImageProcessor.from_pretrained("saltacc/anime-ai-detect")
    model = AutoModelForImageClassification.from_pretrained("saltacc/anime-ai-detect")
    model = model.to(device)

# 3. 최상위 폴더 이름을 포함한 결과 파일명 생성
top_level_folder = os.path.basename(os.path.normpath(image_folder))  # 최상위 폴더 이름 추출
output_file = f"{top_level_folder}_{output_file}"  # 최상위 폴더 이름을 파일명 앞에 추가

# 4. 하위 폴더를 포함한 이미지 처리
results = []

for root, _, files in os.walk(image_folder):
    for filename in files:
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            # 이미지 로드
            image_path = os.path.join(root, filename)
            try:
                image = Image.open(image_path)
            except Exception as e:
                print(f"Error loading image {filename}: {e}")
                continue

            # 5. 분류 수행
            if use_pipeline:
                # Pipeline 방식
                result = pipe(image)
            else:
                # 직접 모델과 프로세서 사용
                inputs = processor(images=image, return_tensors="pt").to(device)
                outputs = model(**inputs)
                logits = outputs.logits
                probs = torch.nn.functional.softmax(logits, dim=1)
                result = probs.detach().cpu().numpy().tolist()

            # 결과 저장 (상대 경로로 저장)
            results.append({"filename": os.path.relpath(image_path, image_folder), "prediction": result})

# 6. 결과 출력
for res in results:
    print(f"Image: {res['filename']}, Prediction: {res['prediction']}")

# 7. 결과를 JSON 파일로 저장
with open(output_file, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)
print(f"Predictions saved to {output_file}")