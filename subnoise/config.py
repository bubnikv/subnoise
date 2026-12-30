"""Model / feature configuration mirroring deepcw-engine `model_narrow.onnx.json`."""
from __future__ import annotations

from dataclasses import dataclass, field

CHARS: list[str] = list(",./0123456789?ABCDEFGHIJKLMNOPQRSTUVWXYZ") + [" "]
BLANK_INDEX = len(CHARS)  # 41
NUM_CLASSES = len(CHARS) + 1  # 42
SPACE_INDEX = CHARS.index(" ")
CHAR_TO_INDEX = {c: i for i, c in enumerate(CHARS)}


@dataclass
class FeatureConfig:
    sample_rate: int = 3200
    fft_length: int = 256
    win_length: int = 256
    hop_length: int = 48
    min_freq_hz: float = 787.5
    max_freq_hz: float = 812.5
    noise_level_quantile: float = 0.9
    # "window": noise_q90_log1p over each window (DeepCW). "running" (track B, B1): the q90 level over the
    # trailing running_s, causal (the first warm_s use the first warm_s), plus a channel log(q90 / q20 floor)
    normalization: str = "window"
    running_s: float = 3.0
    warm_s: float = 1.0
    floor_quantile: float = 0.2
    running_update: int = 8          # frames between level updates (120 ms), held in between
    # "mag": magnitudes (DeepCW). Coherent input (track B, window normalisation only): two more channels with the
    # phase, "logpolar" L cos(phi), L sin(phi) (L the normalised log1p magnitude) or "linear" Re z, Im z / noise
    input_repr: str = "mag"
    # > 0 (running normalisation): a second magnitude from a short Hann window of this many samples (centred,
    # zero-padded to fft_length: the same bins and hop), running-normalised on its own -> one more channel
    # [L, gain, L_short] (multi-resolution input: the 80 ms window blurs the dits of fast CW)
    short_win: int = 0

    @property
    def bin_hz(self) -> float:
        return self.sample_rate / self.fft_length

    @property
    def bin_range(self) -> tuple[int, int]:
        import math

        start = int(math.ceil(self.min_freq_hz / self.bin_hz))
        stop = int(math.floor(self.max_freq_hz / self.bin_hz)) + 1
        return start, stop

    @property
    def n_bins(self) -> int:
        a, b = self.bin_range
        return b - a

    @property
    def center_hz(self) -> float:
        return 0.5 * (self.min_freq_hz + self.max_freq_hz)


@dataclass
class ModelConfig:
    in_channels: int = 1  # >1 for antenna diversity (stacked channels)
    n_freq_bins: int = 3
    frontend_channels: tuple[int, int] = (12, 24)
    frontend_groups: tuple[int, int] = (6, 8)
    d_model: int = 64
    n_heads: int = 4
    ff_dim: int = 128
    n_layers: int = 3
    conv_kernel: int = 15
    num_classes: int = NUM_CLASSES
    dropout: float = 0.1
    output_time_stride: int = 2
    # training-only per-frame heads on the final features: key-down share (logit) and instantaneous SNR500
    # (dB / 10). Not part of the deployed model (DeepCW's graph is the CTC output alone).
    aux_heads: bool = False
    # training-only element head (CWformer's auxiliary): a second CTC over Morse elements (blank, dit, dah,
    # letter gap, word gap) on the final features; not part of the deployed model
    elem_head: bool = False
    # word-completeness head (train.py --aux-trunc, simulator trunc_rule): two logits per output frame, whether the
    # stream's first word is truncated at its start / its last word at its end (the audio cannot show the word's
    # beginning or end: < 5 dits of silence to the stream edge); the text decoder marks such words
    trunc_head: bool = False
    # run-together head (train.py --aux-join, simulator p_prosign): one logit per output frame, whether the character
    # at a letter junction follows without a letter gap (a prosign: the text decoder prints <AR> for "AR")
    join_head: bool = False
    # the input features' normalisation (FeatureConfig.normalization); "running" doubles the input channels
    input_norm: str = "window"
    # Streaming options (track B; the defaults are DeepCW's graph). A model computes each output frame
    # independently of the window it sits in (so a streaming decoder can compute it once and reuse it) when
    # input_norm "running", frontend_norm "batch", pos_enc not "abs" and attn_left > 0.
    frontend_norm: str = "group"   # "group": GroupNorm over the window (DeepCW); "batch": BatchNorm (per frame)
    pos_enc: str = "abs"           # "abs": sinusoidal, absolute in the window; "none"; "rel": learned per-head
    rel_max: int = 128             #   bias by offset s - t, clipped to +-rel_max output frames
    edge_taper: int = 0            # > 0: learned start / end vectors at the stream's real edges, tapered to 0
                                   #   linearly over this many output frames (0 in the interior)
    short_win: int = 0             # FeatureConfig.short_win: per antenna [L, gain, L_short]
    fake_quant_act: int = 0        # > 0: emulate an int8 kernel's per-frame activation quantisation (subnoise/quant.py)
    fake_quant_attn: int = 0       # > 0: also the attention products in int8 (quant.attn_int8; evaluation only)
    end_pad: int = 0               # > 0: at a real stream end, this many (even) input frames "past the end" are
                                   #   appended (log-magnitude 0, gain held) and their outputs dropped (flush)
    attn_left: int = 0             # > 0: banded attention, a frame sees attn_left frames back and attn_right
    attn_right: int = 0            #   ahead (output frames); 0: the whole window
    input_repr: str = "mag"        # FeatureConfig.input_repr: per antenna [L (, gain)] + [phase channels]
    coh_bank: int = 0              # > 0 (input_repr "linear"): learned coherent integrators on (Re, Im) along
    coh_taps: int = 21             #   time, coh_bank complex FIRs of coh_taps frames, log1p|.| replacing them
    # the sequence encoder after the front end (CODEX survey 2026-12-25: cheap M1 candidates):
    # "conformer" (DeepCW's), "tcn" (depthwise-separable residual blocks, dilations 1, 2, 4, ...),
    # "gru" (unidirectional, n_layers layers)
    encoder: str = "conformer"
    tcn_blocks: int = 6
    tcn_kernel: int = 5
    tcn_lookahead: int = 0         # output frames of look-ahead in total (0: causal), given to the first blocks
    # multirate conformer (Zipformer-style; "" = every block at the output rate): per block its frame period in
    # output frames, e.g. "1,2,2,1": the middle blocks at 60 ms (pairs merged by a learned projection, the block's
    # change repeated back to 30 ms and added); their band and relative-bias offsets count in their own frames
    layer_rates: str = ""


@dataclass
class Metadata:
    """Values written to the exported `.onnx.json`, compatible with the deepcw examples."""

    feature: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def to_json(self) -> dict:
        f = self.feature
        return {
            "chars": CHARS,
            "blank_index": BLANK_INDEX,
            "sample_rate": f.sample_rate,
            "fft_length": f.fft_length,
            "win_length": f.win_length,
            "hop_length": f.hop_length,
            "output_time_stride": self.model.output_time_stride,
            "spectrogram_min_freq_hz": f.min_freq_hz,
            "spectrogram_max_freq_hz": f.max_freq_hz,
            "spectrogram_frequency_bins": f.n_bins,
            "normalization": f"noise_q{int(round(f.noise_level_quantile * 100))}_log1p",
            "noise_level_quantile": f.noise_level_quantile,
            "onnx_input_name": "spectrogram",
            "onnx_output_name": "log_probs",
            "onnx_input_layout": ["batch", "channel", "time", "frequency"],
            "onnx_output_layout": ["batch", "time", "class"],
            "channel_count": self.model.in_channels,
            "num_classes": NUM_CLASSES,
            "onnx_input_dtype": "float32",
            "onnx_output_dtype": "float32",
        }
