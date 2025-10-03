import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

class CatProposalFinder:
    def __init__(self, min_window_size=150, max_window_size=300, 
             step_size=80, scale_factor=1.5, confidence_threshold=0.6):
        
        self.min_window_size = min_window_size
        self.max_window_size = max_window_size
        self.step_size = step_size
        self.scale_factor = scale_factor
        self.confidence_threshold = confidence_threshold
        
        self.model = self._load_detection_model()
        
        self.proposals_stats = {
            'total_proposals': 0,
            'positive_proposals': 0,
            'negative_proposals': 0,
            'true_positive': 0,
            'false_positive': 0
        }
    
    def _load_detection_model(self):
        model = fasterrcnn_resnet50_fpn(pretrained=True)
        model.eval()
        return model
    
    def analyze_images(self, image_paths):
        
        all_proposals = []
        
        for img_path in image_paths:
            print(f"\nАнализ изображения: {Path(img_path).name}")
            
            # Шаг 1: Генерация гипотез (регионов) sliding window
            image_proposals = self._generate_sliding_window_proposals(img_path)
            
            # Шаг 2: Классификация гипотез на Positive/Negative
            classified_proposals = self._classify_proposals(image_proposals)
            
            all_proposals.extend(classified_proposals)
        
        # Шаг 3: Валидация и расчет метрик
        validated_proposals = self._validate_proposals(all_proposals)
        
        # Шаг 4: Визуализация результатов
        self._visualize_proposals(validated_proposals, image_paths)
        
        # Вывод результатов
        self._print_results(validated_proposals)
        
        return validated_proposals
    
    def _generate_sliding_window_proposals(self, img_path):
        proposals = []
        
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                return proposals
            
            height, width = img.shape[:2]
            
            # ОПТИМИЗАЦИЯ: используем только 2-3 размера окна
            window_sizes = [150, 220, 300]  # фиксированные размеры вместо цикла
            window_sizes = [size for size in window_sizes if size <= min(height, width)]
            
            for current_size in window_sizes:
                # АДАПТИВНЫЙ шаг: большие окна - больший шаг
                step = max(self.step_size, current_size // 3)
                
                for y in range(0, height - current_size + 1, step):
                    for x in range(0, width - current_size + 1, step):
                        
                        # ДОПОЛНИТЕЛЬНАЯ ФИЛЬТРАЦИЯ: проверяем регион перед добавлением
                        region = img[y:y+current_size, x:x+current_size]
                        
                        # Пропускаем совсем темные или светлые регионы (маловероятно, что там кот)
                        if self._is_unpromising_region(region):
                            continue
                        
                        bbox = [x, y, x + current_size, y + current_size]
                        
                        proposal = {
                            'image_path': img_path,
                            'bbox': bbox,
                            'window_size': current_size,
                            'region': region,
                            'position': (x, y)
                            # УБИРАЕМ original_image чтобы сэкономить память
                        }
                        
                        proposals.append(proposal)
            
            print(f"   Сгенерировано регионов: {len(proposals)}")
            
        except Exception as e:
            print(f"Ошибка генерации гипотез для {img_path}: {e}")
        
        return proposals

    def _is_unpromising_region(self, region):
        """Фильтрация бесперспективных регионов"""
        if region.size == 0:
            return True
        
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        
        # Пропускаем слишком темные или слишком светлые регионы
        if mean_brightness < 30 or mean_brightness > 220:
            return True
        
        # Пропускаем регионы с очень низкой энтропией (однородные)
        entropy = self._calculate_entropy(gray)
        if entropy < 2.0:  # очень однородная текстура
            return True
        
        return False
    
    def _classify_proposals(self, proposals):
        """Классификация гипотез на Positive/Negative с помощью CNN"""
        print("   Классификация регионов...")
        
        for proposal in proposals:
            try:
                # Используем модель для классификации региона
                has_cat, confidence, _ = self.detect_cat(proposal['region'])
                
                proposal['has_cat'] = has_cat
                proposal['detection_confidence'] = confidence
                
                # Классификация как Positive/Negative
                if has_cat and confidence >= self.confidence_threshold:
                    proposal['classification'] = 'Positive'
                    proposal['classification_reason'] = f'Кот обнаружен (confidence: {confidence:.3f})'
                    self.proposals_stats['positive_proposals'] += 1
                else:
                    proposal['classification'] = 'Negative'
                    if not has_cat:
                        proposal['classification_reason'] = 'Кот не обнаружен'
                    else:
                        proposal['classification_reason'] = f'Низкая уверенность (confidence: {confidence:.3f})'
                    self.proposals_stats['negative_proposals'] += 1
                
                self.proposals_stats['total_proposals'] += 1
                
            except Exception as e:
                print(f"Ошибка классификации региона: {e}")
                proposal['classification'] = 'Negative'
                proposal['classification_reason'] = 'Ошибка обработки'
                self.proposals_stats['negative_proposals'] += 1
                self.proposals_stats['total_proposals'] += 1
        
        positive_count = sum(1 for p in proposals if p.get('classification') == 'Positive')
        print(f"   Positive гипотез: {positive_count}")
        print(f"   Negative гипотез: {len(proposals) - positive_count}")
        
        return proposals
    
    def detect_cat(self, image):
        """Детекция кота в регионе изображения"""
        try:
            # Преобразование изображения для модели
            image_tensor = F.to_tensor(image).unsqueeze(0)
            
            with torch.no_grad():
                predictions = self.model(image_tensor)
            
            boxes = predictions[0]['boxes'].cpu().numpy()
            scores = predictions[0]['scores'].cpu().numpy()
            labels = predictions[0]['labels'].cpu().numpy()
            
            cat_detected = False
            max_confidence = 0
            cat_boxes = []
            
            for box, score, label in zip(boxes, scores, labels):
                if label == 17 and score > 0.3:  # Более низкий порог для регионов
                    cat_detected = True
                    max_confidence = max(max_confidence, score)
                    cat_boxes.append({
                        'box': box.astype(int),
                        'confidence': score
                    })
            
            return cat_detected, max_confidence, cat_boxes
            
        except Exception as e:
            print(f"Ошибка детекции: {e}")
            return False, 0, []
    
    def _validate_proposals(self, proposals):
        """Валидация гипотез (точная детекция)"""
        print("\nВАЛИДАЦИЯ ГИПОТЕЗ...")
        
        for proposal in proposals:
            if proposal['classification'] == 'Positive':
                # Точная детекция на оригинальном изображении в области региона
                img = proposal['original_image']
                bbox = proposal['bbox']
                
                # Вырезаем регион для точной проверки
                x1, y1, x2, y2 = bbox
                region = img[y1:y2, x1:x2]
                
                has_cat, confidence, detailed_boxes = self.detect_cat(region)
                
                proposal['validation_cat_detected'] = has_cat
                proposal['validation_confidence'] = confidence
                proposal['detailed_boxes'] = detailed_boxes
                
                if has_cat and confidence >= self.confidence_threshold:
                    proposal['validation'] = 'True Positive'
                    self.proposals_stats['true_positive'] += 1
                else:
                    proposal['validation'] = 'False Positive'
                    self.proposals_stats['false_positive'] += 1
        
        return proposals
    
    def _visualize_proposals(self, proposals, image_paths):
        """Визуализация всех гипотез-регионов"""
        print("\nВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ...")
        
        for img_path in image_paths:
            # Получаем все гипотезы для этого изображения
            img_proposals = [p for p in proposals if p['image_path'] == img_path]
            positive_proposals = [p for p in img_proposals if p.get('validation') == 'True Positive']
            
            if not img_proposals:
                continue
            
            # Загружаем изображение
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Создаем визуализацию
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
            
            # 1. Все гипотезы
            ax1.imshow(img_rgb)
            ax1.set_title(f'Все гипотезы ({len(img_proposals)}) - {Path(img_path).name}', fontsize=14)
            
            for proposal in img_proposals:
                bbox = proposal['bbox']
                color = 'blue'
                if proposal['classification'] == 'Positive':
                    color = 'orange' if proposal.get('validation') != 'True Positive' else 'lime'
                
                rect = patches.Rectangle(
                    (bbox[0], bbox[1]), bbox[2]-bbox[0], bbox[3]-bbox[1],
                    linewidth=2, edgecolor=color, facecolor='none', alpha=0.6
                )
                ax1.add_patch(rect)
            
            # 2. Только True Positive гипотезы
            ax2.imshow(img_rgb)
            ax2.set_title(f'True Positive гипотезы ({len(positive_proposals)})', fontsize=14)
            
            for proposal in positive_proposals:
                bbox = proposal['bbox']
                rect = patches.Rectangle(
                    (bbox[0], bbox[1]), bbox[2]-bbox[0], bbox[3]-bbox[1],
                    linewidth=3, edgecolor='lime', facecolor='none'
                )
                ax2.add_patch(rect)
                
                # Подпись с уверенностью
                ax2.text(bbox[0], bbox[1]-5, f'{proposal["validation_confidence"]:.3f}',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='lime', alpha=0.7),
                        fontsize=8, color='black')
            
            for ax in [ax1, ax2]:
                ax.axis('off')
            
            plt.tight_layout()
            plt.show()
            
            # Детальная информация по True Positive гипотезам
            if positive_proposals:
                print(f"\nTrue Positive гипотезы для {Path(img_path).name}:")
                for i, proposal in enumerate(positive_proposals, 1):
                    bbox = proposal['bbox']
                    print(f"  {i}. Region: {bbox}, Confidence: {proposal['validation_confidence']:.3f}")
    
    def _calculate_metrics(self):
        """Расчет метрик качества"""
        total_positive = self.proposals_stats['positive_proposals']
        true_positive = self.proposals_stats['true_positive']
        false_positive = self.proposals_stats['false_positive']
        
        if total_positive > 0:
            accuracy = true_positive / total_positive
        else:
            accuracy = 0
        
        self.proposals_stats['accuracy'] = accuracy
        
        print(f"   True Positive: {true_positive}")
        print(f"   False Positive: {false_positive}")
        print(f"   Accuracy: {accuracy:.3f}")
    
    def _print_results(self, proposals):
        """Вывод итоговых результатов"""
        self._calculate_metrics()
        
        print("\n" + "="*60)
        print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ ПОИСКА ГИПОТЕЗ-РЕГИОНОВ:")
        print("="*60)
        
        print(f"Всего сгенерировано гипотез: {self.proposals_stats['total_proposals']}")
        print(f"Positive гипотез: {self.proposals_stats['positive_proposals']}")
        print(f"Negative гипотез: {self.proposals_stats['negative_proposals']}")
        print(f"True Positive: {self.proposals_stats['true_positive']}")
        print(f"False Positive: {self.proposals_stats['false_positive']}")
        print(f"Accuracy: {self.proposals_stats['accuracy']:.3f}")
        
        # Группировка по изображениям
        image_stats = {}
        for proposal in proposals:
            img_name = Path(proposal['image_path']).name
            if img_name not in image_stats:
                image_stats[img_name] = {'total': 0, 'positive': 0, 'true_positive': 0}
            
            image_stats[img_name]['total'] += 1
            if proposal['classification'] == 'Positive':
                image_stats[img_name]['positive'] += 1
            if proposal.get('validation') == 'True Positive':
                image_stats[img_name]['true_positive'] += 1
        
        print(f"\nСТАТИСТИКА ПО ИЗОБРАЖЕНИЯМ:")
        for img_name, stats in image_stats.items():
            print(f"  {img_name}: {stats['true_positive']} TP / {stats['positive']} P / {stats['total']} всего")

    def _calculate_entropy(self, image):
        """Расчет энтропии изображения"""
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        return entropy



image_paths = [f"recog_2/{i}.jpg" for i in range(0, 10)]

finder = CatProposalFinder(
    min_window_size=80,
    max_window_size=300,  
    step_size=40,
    scale_factor=1.3,
    confidence_threshold=0.6
)

results = finder.analyze_images(image_paths)
