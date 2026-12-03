"""Persist training checkpoints and JSONL events."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

def save_checkpoint(output, model, tokenizer, optimizer, identity, cursor, torch):
    step = cursor["optimizer_steps"]
    target = output / f"checkpoint-{step:08d}"
    with TemporaryDirectory(prefix=".checkpoint-", dir=output) as temp:
        stage = Path(temp) / "model"
        model.save_pretrained(stage)
        tokenizer.save_pretrained(stage)
        state = dict(identity=identity, cursor=cursor, optimizer=optimizer.state_dict(),
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        torch.save(state, stage / "training_state.pt")
        stage.rename(target)
    return target


def log_event(path, event):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(event, allow_nan=False) + "\n")
