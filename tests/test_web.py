"""The browser engine must agree with PyTorch."""
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from nextten.export import events_json, model_json
from nextten.model import NextTen, Sequences, symmetric_logits
from test_core import fake_actions


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_javascript_matches_pytorch(tmp_path):
    torch.manual_seed(1)
    model = NextTen(d=32, layers=2, heads=4, ctx=32).eval()
    torch.nn.init.normal_(model.head.weight, std=0.5)
    a = fake_actions(n=32, groups=1)
    (tmp_path / "in.json").write_text(json.dumps({"model": model_json(model), "events": events_json(a)}))
    js = ("require('./web/engine.js');const i=JSON.parse(require('fs').readFileSync(process.argv[1]));"
          "console.log(JSON.stringify(new NextTen(i.model).predict(i.events)))")
    got = json.loads(subprocess.run(["node", "-e", js, str(tmp_path / "in.json")], capture_output=True, text=True, check=True).stdout)
    with torch.inference_mode():
        want = symmetric_logits(model, Sequences(a).batch([0], 32)[0]).sigmoid()[0].numpy()
    assert np.abs(np.array(got) - want).max() < 2e-3
