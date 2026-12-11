"""Keep W&B credentials out of serialized experiment configurations."""


def prepare_tracking_config(config):
    """Reject legacy inline keys and remove empty placeholders before logging.

    Authentication belongs in WANDB_API_KEY or `wandb login`, never in YAML.
    Do not include a rejected value in an exception, log, or saved configuration.
    """
    key = config.get("wandb_key")
    if key:
        raise ValueError(
            "Inline W&B credentials are not supported. Remove wandb_key from "
            "the configuration and use WANDB_API_KEY or wandb login."
        )
    if "wandb_key" in config:
        del config["wandb_key"]
    return config
