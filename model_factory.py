"""Small factory for ShuttleNet-family backbones used by analysis scripts."""


def shuttle_model_classes(config):
    model_type = config.get('model_type', 'ShuttleNet')
    if model_type == 'InteractionShuttleNet':
        from InteractionShuttleNet import ShotGenEncoder, ShotGenPredictor
    else:
        from ShuttleNet.ShuttleNet import ShotGenEncoder, ShotGenPredictor
    return ShotGenEncoder, ShotGenPredictor
