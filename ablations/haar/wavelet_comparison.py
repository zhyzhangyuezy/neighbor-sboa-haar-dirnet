import local_forecast as local
import fluctuation_encoders as experiment

direct, trainer, search = experiment.direct, experiment.trainer, experiment.search

original_decompose = trainer.decompose


def haar(window, *, level, method, alpha):
    return original_decompose(window, method="wavelet", wavelet="haar", level=level)


class WaveletDIRNet(local.LocalForecastDIRNet):
    def __init__(self, config):
        backbone = config.get("backbone", config["encoder"])
        super().__init__(dict(config, encoder=backbone))
