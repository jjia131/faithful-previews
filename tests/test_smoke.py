"""End-to-end CLI exercise with a locally constructed tiny pixel model."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from diffusers import UNet2DModel
from noise_correction.model_unet import ResUNet


class SmokeTest(unittest.TestCase):
    def test_noise_cli_checkpoint_and_oracle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model_path = root/'base'
            model = UNet2DModel(sample_size=8,in_channels=3,out_channels=3,layers_per_block=1,
                block_out_channels=(8,16),down_block_types=('DownBlock2D','AttnDownBlock2D'),
                up_block_types=('AttnUpBlock2D','UpBlock2D'),norm_num_groups=4,attention_head_dim=4)
            model.save_pretrained(model_path)
            corrector = ResUNet()
            ckpt = root/'input.pt'
            torch.save(dict(model=corrector.state_dict()),ckpt)
            common = [sys.executable,'-m','experiments.noise','--dataset','church',
                '--model',str(model_path),'--count','2','--batch-size','2',
                '--teacher-steps','4','--device','cpu']
            for name,extra in [('input',['--checkpoint',str(ckpt),'--steps','3','4']),
                               ('oracle',['--updates','2'])]:
                result = subprocess.run(common+['--experiment',name,'--output',str(root/name)]+extra,
                    cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,timeout=180)
                self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
                report = json.loads((root/name/'summary.json').read_text())
                self.assertEqual(report['ddim3']['count'],2)
                if name=='oracle':
                    self.assertLessEqual(report['oracle3']['mse']['mean'],report['ddim3']['mse']['mean']+1e-8)
                else:
                    self.assertIn('dpmpp4',report)
                    self.assertIn('input4',report)


if __name__=='__main__':
    unittest.main()
