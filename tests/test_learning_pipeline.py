import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common.runtime import seed_everything
from lab1.dataset import get_dataloaders
from lab1.model import CustomCNN
from lab3.dataset import split_text
from lab3.model import CharLSTM
from lab4.dataset import SegmentationDataset, split_pairs
from lab4.model import UNet, binary_metrics, segmentation_loss


class LearningPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed_everything(42)

    def test_classification_splits_are_disjoint_reproducible_and_validation_unaugmented(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, count in [('train', 10), ('test', 2)]:
                for label in ('a', 'b'):
                    folder = root / split / label
                    folder.mkdir(parents=True)
                    for i in range(count):
                        Image.new('RGB', (32, 32), (i, 100, 200)).save(folder / f'{i}.png')
            train_tf = lambda image: torch.ones(3, 32, 32)*99
            train, val, test, names = get_dataloaders(root, batch_size=4, train_transform=train_tf)
            other_train, other_val, _, _ = get_dataloaders(root, batch_size=4)
            self.assertFalse(set(train.dataset.indices) & set(val.dataset.indices))
            self.assertEqual(set(train.dataset.indices) | set(val.dataset.indices), set(range(20)))
            self.assertEqual(train.dataset.indices, other_train.dataset.indices)
            self.assertEqual(val.dataset.indices, other_val.dataset.indices)
            self.assertEqual(names, ['a', 'b'])
            self.assertTrue(torch.all(train.dataset[0][0] == 99))
            self.assertLess(val.dataset[0][0].abs().max().item(), 5)
            self.assertEqual(len(test.dataset), 4)

    def test_text_windows_do_not_cross_split_boundaries_and_have_shifted_targets(self):
        text = 'abc\n'*100
        datasets, stoi = split_text(text, seq_length=9)
        lengths = [320, 40, 40]
        for dataset, length in zip(datasets, lengths):
            self.assertEqual(len(dataset.tokens), length)
            x, y = dataset[len(dataset)-1]
            self.assertTrue(torch.equal(x[1:], y[:-1]))
            self.assertEqual(len(x), 9)
        with self.assertRaises(ValueError):
            split_text('a'*90+'z'*10, seq_length=5)

    def test_segmentation_split_and_joint_transforms_preserve_binary_masks(self):
        pairs = [(f'image{i}', f'mask{i}') for i in range(170)]
        parts = split_pairs(pairs)
        self.assertEqual([len(p) for p in parts], [118, 25, 27])
        self.assertEqual(len(set(pair for part in parts for pair in part)), 170)
        with tempfile.TemporaryDirectory() as directory:
            image_path, mask_path = Path(directory)/'image.png', Path(directory)/'mask.png'
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[:, :16] = 3  # идентификатор экземпляра 3 должен преобразоваться в метку класса 1.
            image = np.repeat(((mask > 0)*255).astype(np.uint8)[..., None], 3, axis=2)
            Image.fromarray(image).save(image_path)
            Image.fromarray(mask).save(mask_path)
            ds = SegmentationDataset([(image_path, mask_path)], image_size=32, augment=True)
            for _ in range(4):
                x, y = ds[0]
                self.assertEqual(set(y.unique().tolist()), {0., 1.})
                self.assertTrue(torch.equal(x[0], y[0]))

    def test_metric_definitions(self):
        metrics = binary_metrics(2, 1, 1, 6)
        self.assertAlmostEqual(metrics['iou'], 0.5)
        self.assertAlmostEqual(metrics['dice'], 2/3)
        self.assertAlmostEqual(metrics['pixel_accuracy'], 0.8)
        self.assertEqual(binary_metrics(0, 0, 0, 5)['dice'], 1.)
        self.assertEqual(binary_metrics(0, 0, 2, 5)['iou'], 0.)

    def test_models_can_backpropagate_and_generate_with_saved_vocabulary(self):
        classifier = CustomCNN()
        loss = torch.nn.functional.cross_entropy(classifier(torch.rand(2, 3, 32, 32)), torch.tensor([0, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        segmenter = UNet(base_channels=4)
        logits = segmenter(torch.rand(2, 3, 33, 35))
        self.assertEqual(logits.shape, (2, 1, 33, 35))
        loss = segmentation_loss(logits, torch.zeros_like(logits))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        text_model = CharLSTM(3, embedding_dim=4, hidden_size=8, num_layers=1)
        stoi = {'a': 0, 'b': 1, ' ': 2}
        generated = text_model.generate('ab', stoi, length=10, generator=torch.Generator().manual_seed(1))
        self.assertEqual(len(generated), 12)
        self.assertTrue(generated.startswith('ab'))
        self.assertLessEqual(set(generated), set(stoi))
        with self.assertRaises(ValueError):
            text_model.generate('z', stoi)


if __name__ == '__main__':
    unittest.main()
