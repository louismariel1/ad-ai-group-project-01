import unittest

from src.lora import apply_lora_from_config
from src.models import ClassificationModel, ClassifierHead, ConvBackbone


class LoraTests(unittest.TestCase):
    def test_freezing_keeps_classifier_head_trainable(self):
        model = ClassificationModel(
            ConvBackbone(num_features=4),
            ClassifierHead(input_size=4, projection_size=3, num_classes=2),
        )
        cfg = {"lora": {"rank": 2, "alpha": 4, "dropout": 0.0}}

        apply_lora_from_config(model, cfg, freeze_base=True)

        self.assertTrue(all(param.requires_grad for param in model.head.parameters()))
        self.assertFalse(model.backbone.conv1.weight.requires_grad)
        for layer_name in ("fc1", "fc2", "features"):
            layer = getattr(model.backbone, layer_name)
            self.assertTrue(layer.A.requires_grad)
            self.assertTrue(layer.B.requires_grad)
            self.assertFalse(layer.W.requires_grad)


if __name__ == "__main__":
    unittest.main()
