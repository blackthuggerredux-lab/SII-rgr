# Классификация изображений кошек и собак (ResNet18)

РГР по дисциплине «Системы искусственного интеллекта»  
СибГУТИ, кафедра ПМС, группа ИА-332  
Студент: Зятчин Д.Ю.  
Преподаватель: Брагин К.И.

## Описание
Бинарная классификация изображений (кошка/собака) на основе ResNet18 с transfer learning.

## Результаты
- Accuracy: 0.937
- F1-score: 0.935
- ROC-AUC: 0.988

## Данные
Датасет: [Kaggle — IEEE AI and ML Demystified](https://www.kaggle.com/competitions/ieee-ai-and-ml-demystified)

## Запуск
```bash
pip install -r requirements.txt
python train.py
