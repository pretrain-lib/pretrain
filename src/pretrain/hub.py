"""Hugging Face Hub helpers: open pretrain models straight from the Hub, and upload them.

>>> from pretrain import load_model
>>> model = load_model("your-name/your-pretrain-model")      # downloads + opens
>>> from pretrain.hub import push_to_hub
>>> push_to_hub("runs/my-lm/final", "your-name/my-lm")        # uploads (private by default)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Union

PRETRAIN_MARKERS = ("pretrain_config.json", "pretrain_tokenizer.json")


def _looks_like_repo_id(s: str) -> bool:
    parts = s.split("/")
    return len(parts) == 2 and all(parts) and not s.startswith((".", "/", "~")) and "\\" not in s


def is_pretrain_folder(path: Union[str, os.PathLike]) -> bool:
    p = Path(path)
    if (p / "pretrain_config.json").exists():
        return True
    cfg = p / "config.json"
    if cfg.exists():
        try:
            return "pretrain_model_type" in json.loads(cfg.read_text())
        except Exception:
            return False
    return False


def is_pretrain_repo(repo_id: str, revision: Optional[str] = None, token=None) -> bool:
    """True if a Hub repo holds a model saved in pretrain's own format."""
    from huggingface_hub import hf_hub_download

    for name in ("pretrain_config.json", "config.json"):
        try:
            f = hf_hub_download(repo_id, name, revision=revision, token=token)
        except Exception:
            continue
        if name == "pretrain_config.json":
            return True
        try:
            return "pretrain_model_type" in json.loads(Path(f).read_text())
        except Exception:
            return False
    return False


def resolve_model_path(name_or_path: Union[str, os.PathLike], revision: Optional[str] = None,
                       token=None) -> Optional[Path]:
    """Local folder -> itself. Hub repo in pretrain format -> downloaded snapshot folder.

    Returns ``None`` for anything else (e.g. a regular transformers/diffusers Hub model).
    """
    p = Path(str(name_or_path))
    if p.exists():
        return p
    s = str(name_or_path)
    if not _looks_like_repo_id(s):
        return None
    if not is_pretrain_repo(s, revision=revision, token=token):
        return None
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(s, revision=revision, token=token))


MODEL_CARD = """---
library_name: pretrain
tags:
- pretrain
- {kind}
---

# {name}

Made with [pretrain](https://pypi.org/project/pretrain/).

```bash
pip install pretrain
pretrain generate --model {repo_id} --prompt "{prompt}"
```

```python
from pretrain import load_model
model = load_model("{repo_id}")
```
"""


def push_to_hub(folder: Union[str, os.PathLike], repo_id: str, private: bool = True,
                hf_format: bool = False, token=None, commit_message: str = "Upload with pretrain") -> str:
    """Upload a model folder saved by pretrain to the Hugging Face Hub.

    Args:
        folder: e.g. ``runs/my-lm/final``.
        repo_id: ``"your-name/model-name"``.
        private: create the repo as private (default).
        hf_format: for text models, upload the standard Llama export instead, so it also opens
            with ``transformers`` and other tools. pretrain can open either format.

    Returns:
        The repo URL.
    """
    import tempfile

    from huggingface_hub import HfApi

    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(folder)
    kind = "text-to-image" if (folder / "pretrain_config.json").exists() else "text-generation"
    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        upload_dir = folder
        if hf_format and kind == "text-generation":
            from .models import PretrainLM
            from .tokenizers import load_tokenizer

            m = PretrainLM.from_pretrained(folder)
            upload_dir = Path(tmp) / "hf"
            m.save_hf(upload_dir, tokenizer=load_tokenizer(folder))
        readme = upload_dir / "README.md"
        if not readme.exists():
            prompt = "a red cube" if kind == "text-to-image" else "Once upon a time"
            card = MODEL_CARD.format(kind=kind, name=repo_id.split("/")[-1], repo_id=repo_id, prompt=prompt)
            if upload_dir == folder:
                api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo_id,
                                commit_message=commit_message)
            else:
                readme.write_text(card)
        api.upload_folder(folder_path=str(upload_dir), repo_id=repo_id, commit_message=commit_message)
    return f"https://huggingface.co/{repo_id}"
