"""aptgan / wallgan networks, same code as the notebooks, importable from anywhere.

    Generator(in_ch=5)       aptgan: 5 trace channels -> walkable logits
    Generator(in_ch=1)       wallgan: aptgan prob -> walkable logits (in_ch=3 was the leaky ep19 setup)
    Discriminator(in_ch=6/2) conditional PatchGAN (input channels + 1 map)
    UnetGenerator(in_ch=1)   pix2pix 8-level U-Net, drop-in for Generator; H, W must be multiples of 256
    PatchDiscriminator(in_ch=2)  pix2pix conditional D, drop-in for Discriminator
    load_generator(path, in_ch=None)  -> (generator in eval mode, epoch); arch + in_ch read from the weights

    Every generator has .in_ch and .multiple (side lengths it needs); run_pipeline pads/crops with them.
"""
import torch
import torch.nn as nn


class ResidBlock(nn.Module):
    """conv -> norm -> relu -> conv -> norm, then add the input back"""
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.InstanceNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.InstanceNorm2d(ch),
        )

    def forward(self, x):
        return x + self.body(x)


class Generator(nn.Module):
    """ResNet-style generator following SmallMap: stem, 2 downs, 6 residual blocks, 2 ups, head"""
    def __init__(self, in_ch=5, out_ch=1, ch=64, n_blocks=6):
        super().__init__()
        self.in_ch, self.multiple = in_ch, 4
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, kernel_size=7, padding=3, padding_mode="reflect"),
            nn.InstanceNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(ch, ch * 2, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(ch * 2),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(ch * 2, ch * 4, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(ch * 4),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResidBlock(ch * 4) for _ in range(n_blocks)])
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(ch * 4, ch * 2, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ch * 2),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(ch * 2, ch, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(ch, out_ch, kernel_size=7, padding=3, padding_mode="reflect")

    def forward(self, x):
        x = self.stem(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.blocks(x)
        x = self.up1(x)
        x = self.up2(x)
        return self.head(x)


class Discriminator(nn.Module):
    """conditional PatchGAN: (input channels + map) -> 30x30 patch logits for 256x256 input"""
    def __init__(self, in_ch=5 + 1, ndf=64):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_ch, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, ndf * 8, 4, 1, 1, bias=False),
            nn.InstanceNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, 4, 1, 1),
        )

    def forward(self, x, y):
        return self.main(torch.cat([x, y], dim=1))


# https://github.com/akanametov/pix2pix/tree/main
# ---------------------------------------------------------------- pix2pix (Isola et al.) U-Net + PatchGAN
# adapted from an online pix2pix implementation. Changes from that code:
#   - in/out channels are arguments (it hardcoded 3 -> 3 for RGB)
#   - NO tanh at the end: we return logits like Generator, because train_wall uses BCEWithLogits and
#     sigmoid(logits) for D. tanh would cap the logits at +-1, so sigmoid could never go past 0.27..0.73
#   - D takes forward(x, y) and in_ch = input channels + 1 map, same as Discriminator
class EncoderBlock(nn.Module):
    """lrelu -> conv(stride 2) -> batchnorm"""
    def __init__(self, inplanes, outplanes, kernel_size=4, stride=2, padding=1, norm=True):
        super().__init__()
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.conv = nn.Conv2d(inplanes, outplanes, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(outplanes) if norm else None

    def forward(self, x):
        fx = self.conv(self.lrelu(x))
        return self.bn(fx) if self.bn is not None else fx


class DecoderBlock(nn.Module):
    """relu -> transposed conv(stride 2) -> batchnorm -> optional dropout"""
    def __init__(self, inplanes, outplanes, kernel_size=4, stride=2, padding=1, dropout=False):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.deconv = nn.ConvTranspose2d(inplanes, outplanes, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(outplanes)
        self.dropout = nn.Dropout2d(p=0.5, inplace=True) if dropout else None

    def forward(self, x):
        fx = self.bn(self.deconv(self.relu(x)))
        return self.dropout(fx) if self.dropout is not None else fx


class UnetGenerator(nn.Module):
    """8 stride-2 downs (256 -> 1x1 bottleneck) and 8 ups with skip connections; returns logits"""
    def __init__(self, in_ch=1, out_ch=1, ngf=64):
        super().__init__()
        self.in_ch, self.multiple = in_ch, 256
        c = [ngf, ngf * 2, ngf * 4, ngf * 8, ngf * 8, ngf * 8, ngf * 8, ngf * 8]
        self.encoder1 = nn.Conv2d(in_ch, c[0], kernel_size=4, stride=2, padding=1)
        self.encoder2 = EncoderBlock(c[0], c[1])
        self.encoder3 = EncoderBlock(c[1], c[2])
        self.encoder4 = EncoderBlock(c[2], c[3])
        self.encoder5 = EncoderBlock(c[3], c[4])
        self.encoder6 = EncoderBlock(c[4], c[5])
        self.encoder7 = EncoderBlock(c[5], c[6])
        self.encoder8 = EncoderBlock(c[6], c[7], norm=False)

        self.decoder8 = DecoderBlock(c[7], c[6], dropout=True)
        self.decoder7 = DecoderBlock(2 * c[6], c[5], dropout=True)
        self.decoder6 = DecoderBlock(2 * c[5], c[4], dropout=True)
        self.decoder5 = DecoderBlock(2 * c[4], c[3])
        self.decoder4 = DecoderBlock(2 * c[3], c[2])
        self.decoder3 = DecoderBlock(2 * c[2], c[1])
        self.decoder2 = DecoderBlock(2 * c[1], c[0])
        self.decoder1 = nn.ConvTranspose2d(2 * c[0], out_ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        e1 = self.encoder1(x)      # (B,  64, 128, 128)
        e2 = self.encoder2(e1)     # (B, 128,  64,  64)
        e3 = self.encoder3(e2)     # (B, 256,  32,  32)
        e4 = self.encoder4(e3)     # (B, 512,  16,  16)
        e5 = self.encoder5(e4)     # (B, 512,   8,   8)
        e6 = self.encoder6(e5)     # (B, 512,   4,   4)
        e7 = self.encoder7(e6)     # (B, 512,   2,   2)
        e8 = self.encoder8(e7)     # (B, 512,   1,   1)
        d = torch.cat([self.decoder8(e8), e7], 1)
        d = torch.cat([self.decoder7(d), e6], 1)
        d = torch.cat([self.decoder6(d), e5], 1)
        d = torch.cat([self.decoder5(d), e4], 1)
        d = torch.cat([self.decoder4(d), e3], 1)
        d = torch.cat([self.decoder3(d), e2], 1)
        d = torch.cat([torch.relu(self.decoder2(d)), e1], 1)
        return self.decoder1(d)    # (B, out_ch, 256, 256) logits, no tanh


class BasicBlock(nn.Module):
    """conv(stride 2) -> optional instancenorm -> lrelu"""
    def __init__(self, inplanes, outplanes, kernel_size=4, stride=2, padding=1, norm=True):
        super().__init__()
        self.conv = nn.Conv2d(inplanes, outplanes, kernel_size, stride, padding)
        self.isn = nn.InstanceNorm2d(outplanes) if norm else None
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        fx = self.conv(x)
        if self.isn is not None:
            fx = self.isn(fx)
        return self.lrelu(fx)


class PatchDiscriminator(nn.Module):
    """their ConditionalDiscriminator: (input channels + map) -> 15x15 patch logits for 256x256 input"""
    def __init__(self, in_ch=2, ndf=64):
        super().__init__()
        self.block1 = BasicBlock(in_ch, ndf, norm=False)
        self.block2 = BasicBlock(ndf, ndf * 2)
        self.block3 = BasicBlock(ndf * 2, ndf * 4)
        self.block4 = BasicBlock(ndf * 4, ndf * 8)
        self.block5 = nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1)

    def forward(self, x, y):
        fx = torch.cat([x, y], dim=1)
        for block in (self.block1, self.block2, self.block3, self.block4, self.block5):
            fx = block(fx)
        return fx


def load_generator(path, in_ch=None, device="mps"):
    """our own checkpoints (they hold a few non-tensor values, so weights_only=False).
       Architecture and in_ch come from the weights, so old ResNet and new U-Net checkpoints both load."""
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck["G"]
    unet = "encoder1.weight" in sd
    found = sd["encoder1.weight" if unet else "stem.0.weight"].shape[1]
    if in_ch is not None and in_ch != found:
        raise ValueError(f"{path}: weights take {found} input channels, not {in_ch}")
    g = (UnetGenerator if unet else Generator)(in_ch=found).to(device)
    g.load_state_dict(sd)
    g.eval()
    return g, ck["epoch"]
