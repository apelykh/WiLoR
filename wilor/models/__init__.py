from .mano_wrapper import MANO
from .wilor import WiLoR

from .discriminator import Discriminator

def load_wilor(checkpoint_path, cfg_path, config_only=False, mano_data_dir='./mano_data/', init_renderer=False):
    """Load the WiLoR model and its config.

    Args:
        checkpoint_path: Model checkpoint (not read when ``config_only``).
        cfg_path: Model config yaml.
        config_only: Return only the (patched) config.
        mano_data_dir: Directory holding the MANO model files and ``mano_mean_params.npz``.
        init_renderer: Build the training-time mesh/skeleton renderers (needs OpenGL).
    Returns:
        ``(model, model_cfg)``, or ``model_cfg`` when ``config_only``.
    """
    import os
    from wilor.configs import get_config
    model_cfg = get_config(cfg_path, update_cachedir=True)

    # Override some config values, to crop bbox correctly
    if ('vit' in model_cfg.MODEL.BACKBONE.TYPE) and ('BBOX_SHAPE' not in model_cfg.MODEL):
        
        model_cfg.defrost()
        assert model_cfg.MODEL.IMAGE_SIZE == 256, f"MODEL.IMAGE_SIZE ({model_cfg.MODEL.IMAGE_SIZE}) should be 256 for ViT backbone"
        model_cfg.MODEL.BBOX_SHAPE = [192,256]
        model_cfg.freeze()

    # Update config to be compatible with demo
    if ('PRETRAINED_WEIGHTS' in model_cfg.MODEL.BACKBONE):
        model_cfg.defrost()
        model_cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS')
        model_cfg.freeze()
        
        # Update config to be compatible with demo

    if ('DATA_DIR' in model_cfg.MANO):
        model_cfg.defrost()
        model_cfg.MANO.DATA_DIR    = mano_data_dir
        model_cfg.MANO.MODEL_PATH  = mano_data_dir
        model_cfg.MANO.MEAN_PARAMS = os.path.join(mano_data_dir, 'mano_mean_params.npz')
        model_cfg.freeze()

    if config_only:
        return model_cfg

    print('Loading ', checkpoint_path)
    model = WiLoR.load_from_checkpoint(checkpoint_path, strict=False, cfg=model_cfg,
                                       init_renderer=init_renderer)
    return model, model_cfg
