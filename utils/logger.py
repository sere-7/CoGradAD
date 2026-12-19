"""One readable log shared by training and all target evaluations."""

import logging
from pathlib import Path


def get_logger(save_path, config, *, checkpoint_path=None):
    output = Path(save_path)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "log.txt"
    new_log = not path.exists() or path.stat().st_size == 0

    logger = logging.getLogger("cogradad")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = False
    logger.setLevel(logging.INFO)

    # Training starts a fresh run. Each evaluation process appends to its log.
    mode = "x" if checkpoint_path is None else "a"
    logger.addHandler(logging.FileHandler(path, mode=mode, encoding="utf-8"))
    console = logging.StreamHandler()
    console.addFilter(lambda record: not getattr(record, "file_only", False))
    logger.addHandler(console)

    if new_log:
        backbone = config.get("backbone_type", "clip")
        model = Path(config["model_path"]).name
        logger.info("Backbone  %s (%s)", backbone, model)
        logger.info("Train     %s", config["source_dataset"])
        logger.info("Output    %s", output)
    if checkpoint_path is not None and (new_log or Path(checkpoint_path).resolve() != output.resolve() / "final.pth"):
        logger.info("Weights   %s", checkpoint_path)
    return logger
