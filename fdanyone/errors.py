class FourDAnyoneError(RuntimeError):
    pass

class ConfigurationError(FourDAnyoneError):
    pass

class AssetError(FourDAnyoneError):
    pass

class VideoContractError(FourDAnyoneError):
    pass
