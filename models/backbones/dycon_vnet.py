"""Binary V-Net 5+ with a training-only DyCON projection head."""
from torch import nn

from core.registry import MODELS
from models.backbones.vnet import VNet


@MODELS.register("dycon_vnet")
class DyCONVNet(VNet):
    CAPABILITIES = {"segmentation", "contrastive"}

    def __init__(self, in_channels=1, num_classes=2, n_filters=16, num_stages=5,
                 normalization="instancenorm", has_dropout=False, has_residual=False,
                 deep_supervision=False, anisotropic_kernels=True, skip_mode="concat",
                 activation="leaky_relu", overlap_downsample=True, outer_convs=2,
                 projection_dim=256):
        if num_classes != 2 or num_stages != 5 or deep_supervision:
            raise ValueError("DyCON requires binary V-Net 5 without deep supervision")
        super().__init__(
            in_channels=in_channels, num_classes=num_classes, n_filters=n_filters,
            num_stages=num_stages, normalization=normalization, has_dropout=has_dropout,
            has_residual=has_residual, anisotropic_kernels=anisotropic_kernels,
            skip_mode=skip_mode, activation=activation, overlap_downsample=overlap_downsample,
            outer_convs=outer_convs,
        )
        self.projection = nn.Sequential(
            nn.Conv3d(16 * n_filters, 2 * projection_dim, 1, bias=False),
            nn.InstanceNorm3d(2 * projection_dim, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(2 * projection_dim, projection_dim, 1, bias=False),
            nn.InstanceNorm3d(projection_dim, affine=True),
        )

    def forward(self, x, return_embeddings=False, **kwargs):
        if not return_embeddings:
            return super().forward(x, **kwargs)
        features = self.encoder(x)
        logits, _ = self.decoder(features)
        return {"seg": logits, "embeddings": self.projection(features[-1])}
