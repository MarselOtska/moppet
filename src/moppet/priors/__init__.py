"""Phase 3 learned photo->morph priors and clean-room `BodyWrap` mesh projection."""

from moppet.priors.body_wrap import (
    PROTECTED_CREVICE_NAMES,
    BodyWrapResult,
    body_wrap_mesh,
)
from moppet.priors.morph_regressor import (
    MorphRegressorNet,
    SyntheticMorphDatasetSpec,
    extract_dinov2_embeddings,
    load_morph_regressor_checkpoint,
    predict_morph_weights,
    save_morph_regressor_checkpoint,
    train_morph_regressor_step,
)

__all__ = [
    "BodyWrapResult",
    "MorphRegressorNet",
    "PROTECTED_CREVICE_NAMES",
    "SyntheticMorphDatasetSpec",
    "body_wrap_mesh",
    "extract_dinov2_embeddings",
    "load_morph_regressor_checkpoint",
    "predict_morph_weights",
    "save_morph_regressor_checkpoint",
    "train_morph_regressor_step",
]
