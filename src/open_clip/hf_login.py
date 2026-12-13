import os

from huggingface_hub import login

def login_to_hf():
    """Authenticate with the token stored in ``HF_TOKEN``."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Run `huggingface-cli login` or export HF_TOKEN."
        )
    login(token=token)
