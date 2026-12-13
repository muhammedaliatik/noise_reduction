"""Küçük 2D STFT U-Net Mimarisi ve Kayıp İşlevleri (~1.94M Parametre).

STFT genlik spektrogramı üzerinde güç sıkıştırması (`mag ** 0.3`) ile [0, 1] oran
maskesi (IRM) tahmin eder ve gürültülü fazı koruyarak ters STFT uygular.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallSTFTUNet2D(nn.Module):
    def __init__(
        self,
        base_ch: int = 16,
        n_fft: int = 512,
        hop_length: int = 128,
        win_length: int = 512,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

        c1, c2, c3, c4, cb = base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16
        self.enc1 = DoubleConv2D(1, c1)
        self.enc2 = DoubleConv2D(c1, c2)
        self.enc3 = DoubleConv2D(c2, c3)
        self.enc4 = DoubleConv2D(c3, c4)
        self.pool = nn.MaxPool2d(2, 2)

        self.bottleneck = DoubleConv2D(c4, cb)

        self.up4 = nn.ConvTranspose2d(cb, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv2D(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv2D(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv2D(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv2D(c1 * 2, c1)

        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)

    def stft_analyze(self, wav: torch.Tensor):
        X = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
        )
        mag = X.abs().clamp_min(1e-7)
        unit_phase = X / mag
        return mag, unit_phase

    def forward(self, noisy_wav: torch.Tensor):
        orig_len = noisy_wav.shape[-1]
        noisy_mag, noisy_phase = self.stft_analyze(noisy_wav)  # [B, F, T]

        x = (noisy_mag ** 0.3).unsqueeze(1)  # [B, 1, F, T]
        _, _, f_bins, t_frames = x.shape

        pad_f = (16 - (f_bins % 16)) % 16
        pad_t = (16 - (t_frames % 16)) % 16
        if pad_f > 0 or pad_t > 0:
            x = F.pad(x, (0, pad_t, 0, pad_f), mode="replicate")

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        mask = torch.sigmoid(self.out_conv(d1))[:, 0, :f_bins, :t_frames]
        enh_mag = mask * noisy_mag
        enh_stft = enh_mag * noisy_phase

        enh_wav = torch.istft(
            enh_stft,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            length=orig_len,
        )
        return enh_wav, enh_mag


def batch_neg_sisdr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    est_zm = est - est.mean(dim=-1, keepdim=True)
    ref_zm = ref - ref.mean(dim=-1, keepdim=True)
    ref_energy = torch.sum(ref_zm ** 2, dim=-1, keepdim=True) + eps
    scale = torch.sum(est_zm * ref_zm, dim=-1, keepdim=True) / ref_energy
    proj = scale * ref_zm
    noise = est_zm - proj
    ratio = (torch.sum(proj ** 2, dim=-1) + eps) / (torch.sum(noise ** 2, dim=-1) + eps)
    sisdr = 10.0 * torch.log10(ratio).clamp(min=-30.0, max=35.0)
    return -sisdr.mean()


def compute_unet_loss(
    model: SmallSTFTUNet2D,
    enh_wav: torch.Tensor,
    enh_mag: torch.Tensor,
    clean_wav: torch.Tensor,
    loss_mode: str,
) -> torch.Tensor:
    clean_mag, _ = model.stft_analyze(clean_wav)
    if loss_mode == "mag_l1":
        return F.l1_loss(enh_mag, clean_mag)
    if loss_mode == "compressed_hybrid":
        comp_loss = F.mse_loss(enh_mag ** 0.3, clean_mag ** 0.3)
        sisdr_term = 0.02 * batch_neg_sisdr(enh_wav, clean_wav)
        return comp_loss + sisdr_term
    raise ValueError(f"Bilinmeyen loss_mode: {loss_mode}")
