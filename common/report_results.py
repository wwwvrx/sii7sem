import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(lab, name):
    path = ROOT / lab / 'results' / name
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    labs = ['lab1', 'lab2',
            'lab3', 'lab4']
    configs = [read(lab, 'experiment_config.json') for lab in labs]
    metrics = [read(lab, 'evaluation_metrics.json') for lab in labs]
    base, augmented, text, seg = metrics
    cmp = read(labs[1], 'comparison_metrics.json')
    aug_base_config = {k: v for k, v in configs[1].items() if k != 'augmentation'}
    if configs[0] != aug_base_config:
        raise ValueError('Результаты №1 и №2 имеют несовместимые параметры')
    if cmp['baseline_test_acc'] != base['test_acc'] or cmp['augmented_test_acc'] != augmented['test_acc']:
        raise ValueError('Сравнение не соответствует текущим результатам моделей')
    base_val = read(labs[0], 'training_history.json')['val_acc']
    aug_val = read(labs[1], 'training_history.json')['val_acc']
    base_best_epoch = base_val.index(max(base_val)) + 1
    aug_best_epoch = aug_val.index(max(aug_val)) + 1
    test_size = int(base['report']['macro avg']['support'])
    splits = read(labs[3], 'data_split.json')
    delta = cmp['gain_percentage_points']
    conclusion = ('Точность с аугментацией выше базовой в этом запуске.' if delta > 0 else
                  'Повышение точности в этом запуске не получено.' if delta < 0 else
                  'Точность в этом запуске не изменилась.')
    content = f'''# Фактически выполненные эксперименты

Результаты обученных моделей собраны из JSON-файлов в `results/`.
Команды запуска, источники данных и методика приведены в отчётах Jupyter.

- [№1. Классификация изображений](lab1/report.ipynb)
- [№2. Аугментация данных](lab2/report.ipynb)
- [№3. Генерация текстов](lab3/report.ipynb)
- [№4. Сегментация изображений](lab4/report.ipynb)

Для запуска из корня проекта создайте виртуальное окружение и установите зависимости.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Скрипты обучения скачивают датасеты при первом запуске. После повторного обучения
отчёт обновляется командой `.venv/bin/python common/report_results.py`.

## №1. Классификация изображений

Использован CIFAR-10 (`{Path(configs[0]['dataset']).name}`). Модель
`{configs[0]['model']}` обучалась {configs[0]['epochs']} эпох с seed={configs[0]['seed']},
batch_size={configs[0]['batch_size']} и lr={configs[0]['lr']}. Для validation выделено
{configs[0]['val_fraction']:.0%} исходной обучающей выборки. Тестовая выборка содержит
{test_size:,} изображений.

- Test accuracy: **{base['test_acc']:.2%}**.
- Test cross entropy: {base['test_loss']:.4f}.
- Macro F1: {base['report']['macro avg']['f1-score']:.4f}.
- Лучшая validation accuracy — {max(base_val):.2%} на эпохе {base_best_epoch}.

![Примеры классификации](lab1/results/classification_samples.png)

[Полный отчёт](lab1/results/evaluation_report.txt)

## №2. Аугментация данных

Использован режим `{configs[1]['augmentation']}`. Данные, разбиение и параметры обучения
соответствуют №1. Используются тестовые оценки лучших по validation моделей.

- Test accuracy без аугментации: **{base['test_acc']:.2%}**.
- Test accuracy с аугментацией: **{augmented['test_acc']:.2%}**.
- Разница в test accuracy составила **{delta:+.2f} п.п.**
- Лучшая validation accuracy с аугментацией — {max(aug_val):.2%} на эпохе {aug_best_epoch}.

{conclusion} Парный эксперимент выполнен с одним seed.

![Сравнение реально обученных моделей](lab2/results/baseline_vs_augmented_comparison.png)

[Выводы и применённые преобразования](lab2/results/comparison_report.txt)

## №3. Генерация текстов

Символьная LSTM; Tiny Shakespeare, {text['characters']:,} символов,
словарь {text['vocab_size']} символов. Непересекающиеся последовательные части
80/10/10, окна длиной {configs[2]['seq_length']}. Обучение: {configs[2]['epochs']} эпох,
лучшая по validation loss эпоха: {text['best_epoch']}.

- Test cross entropy: **{text['test_loss']:.4f}**.
- Test perplexity: **{text['test_perplexity']:.2f}**.

Модель генерирует текст посимвольно из заданного начала. При низкой температуре
результат более предсказуем, при высокой встречается больше необычных сочетаний.
Остаются грамматические и смысловые ошибки: это небольшая LSTM, обученная с нуля.

[Генерации при трёх температурах](lab3/results/generated_samples.txt)

![Обучение LSTM](lab3/results/training_curves.png)

## №4. Сегментация изображений

U-Net; Penn-Fudan, бинарная семантическая сегментация «пешеход / фон».
Train/validation/test: {len(splits['train'])}/{len(splits['validation'])}/{len(splits['test'])} изображений.
Размер {configs[3]['image_size']}×{configs[3]['image_size']}; {configs[3]['epochs']} эпох,
лучшая по validation Dice эпоха: {seg['best_epoch']}.

- Test foreground IoU: **{seg['iou']:.4f}**.
- Test foreground Dice: **{seg['dice']:.4f}**.
- Test pixel accuracy: **{seg['pixel_accuracy']:.2%}**.

Модель выделяет пешеходов, но иногда захватывает фон и пропускает части объектов.
Метрики рассчитаны на уменьшенных масках и микроусреднены по пикселям; pixel
accuracy дополняет IoU/Dice, поскольку большая доля фона сама по себе повышает accuracy.

![Примеры сегментации](lab4/results/segmentation_samples.png)

## Проверка работоспособности

Выполнены быстрые запуски всех четырёх работ, затем обучение с указанными выше
параметрами.
Проверены генерация из сохранённой LSTM и получение PNG-маски сохранённой U-Net.
Пять автоматических проверок пройдены: разбиение классификации и отсутствие
аугментации на validation; границы текстовых окон; парные преобразования масок;
формулы метрик; формы выходов и градиенты моделей.
'''
    (ROOT / 'RESULTS.md').write_text(content, encoding='utf-8')
    print(ROOT / 'RESULTS.md')


if __name__ == '__main__':
    main()
