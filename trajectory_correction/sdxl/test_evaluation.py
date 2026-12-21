import math
import unittest

import torch

from eval_common import per_image_metrics, summarize


class EvaluationTest(unittest.TestCase):
    def test_metrics_use_continuous_zero_to_one_rgb(self):
        predicted = torch.zeros(2, 1, 2, 2)
        target = torch.ones_like(predicted)
        metrics = per_image_metrics(predicted, target, predicted, target)
        self.assertTrue(torch.equal(metrics["latent_mse"], torch.ones(2)))
        self.assertTrue(torch.equal(metrics["mse"], torch.full((2,), .25)))
        self.assertTrue(torch.allclose(metrics["psnr"],
                                       torch.full((2,), 10 * math.log10(4))))

    def test_summary_separates_methods_and_cfg(self):
        rows = []
        for method_index, method in enumerate(("baseline", "raw", "ema")):
            for cfg in (1.0, 3.0):
                value = method_index + cfg
                rows.append({"method": method, "cfg": cfg, "latent_mse": value,
                             "mse": value + 1, "psnr": value + 2})
        report = summarize(rows)
        self.assertEqual(report["count"], 6)
        self.assertEqual(report["overall"]["raw"]["count"], 2)
        self.assertEqual(report["by_cfg"]["ema"]["3.0"]["latent_mse"], 5.0)
        self.assertEqual(report["per_cfg"]["3.0"]["ema"]["latent_mse"], 5.0)
        self.assertEqual(report["per_cfg"]["1.0"]["baseline"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
