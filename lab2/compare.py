import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_comparison(baseline_history, augmented_history, baseline_test_acc,
                    augmented_test_acc, save_dir='lab2/results',
                    aug_level='standard'):
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for history, name in [(baseline_history, 'Без аугментации'), (augmented_history, 'С аугментацией')]:
        epochs = range(1, len(history['train_loss']) + 1)
        axes[0].plot(epochs, history['val_loss'], label=name)
        axes[1].plot(epochs, [a*100 for a in history['val_acc']], label=name)
    axes[0].set(title='Validation loss', xlabel='Эпоха', ylabel='Cross entropy')
    axes[1].set(title='Validation accuracy', xlabel='Эпоха', ylabel='%')
    for ax in axes[:2]:
        ax.legend()
        ax.grid(alpha=0.3)
    bars = axes[2].bar(['Без аугментации', 'С аугментацией'],
                       [baseline_test_acc*100, augmented_test_acc*100], color=['steelblue', 'seagreen'])
    axes[2].bar_label(bars, fmt='%.2f%%')
    axes[2].set(title='Независимый test', ylabel='Accuracy, %', ylim=(0, 105))
    fig.tight_layout()
    fig.savefig(out / 'baseline_vs_augmented_comparison.png', dpi=160)
    plt.close(fig)
    gain = (augmented_test_acc-baseline_test_acc)*100
    transforms = 'RandomCrop(32, padding=4), RandomHorizontalFlip, RandomRotation(12°)'
    if aug_level == 'advanced':
        transforms = ('RandomCrop(32, padding=4), RandomHorizontalFlip, RandomRotation(15°), '
                      'RandomAffine, ColorJitter, RandomErasing')
    conclusion = ('В этом эксперименте аугментация повысила точность.' if gain > 0 else
                  'В этом эксперименте повышение точности не получено. Требуется подбор режима и/или числа эпох.'
                  if gain < 0 else 'В этом эксперименте точность не изменилась.')
    report = (f'Лабораторная №2\nАугментации: {transforms}\n'
              f'Baseline test accuracy: {baseline_test_acc:.4%}\n'
              f'Augmented test accuracy: {augmented_test_acc:.4%}\n'
              f'Изменение точности: {gain:+.2f} п.п.\n{conclusion}\n'
              'Модель выбирается по validation accuracy; test не используется для выбора эпохи.\n'
              'Один запуск не оценивает разброс между случайными инициализациями.\n'
              'Train accuracy получена в режиме обучения (Dropout, аугментация), поэтому её разность\n'
              'с validation accuracy сама по себе не доказывает устранение переобучения.\n')
    (out / 'comparison_report.txt').write_text(report, encoding='utf-8')
    (out / 'comparison_metrics.json').write_text(json.dumps({
        'baseline_test_acc': baseline_test_acc, 'augmented_test_acc': augmented_test_acc,
        'gain_percentage_points': gain, 'augmentation': aug_level}, indent=2))
    print(report)
