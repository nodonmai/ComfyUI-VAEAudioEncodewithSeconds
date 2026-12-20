import torch
import torchaudio
import comfy.model_management
from typing_extensions import override

# Modern ComfyUI API support with fallback to classic node interface
try:
    from comfy_api.latest import ComfyExtension, IO
    MODERN_API = True
except ImportError:
    MODERN_API = False


def encode_vae_audio(vae, audio, seconds=0.0, max_duration=900.0, batch_size=1):
    if audio is None:
        raise ValueError("VAEAudioEncodeWithSeconds: input audio is None.")

    sample_rate = audio["sample_rate"]
    waveform = audio["waveform"]
    vae_sample_rate = getattr(vae, "audio_sample_rate", 44100)
    downscale_ratio = getattr(vae, "downscale_ratio_temporal", 2048)

    # 1. Resample to VAE native sample rate if needed
    if vae_sample_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, vae_sample_rate)
        sample_rate = vae_sample_rate

    # 2. Determine target duration based on "seconds" connection & max_duration
    # If seconds is passed from a music generation node (> 0), use that; otherwise fall back to max_duration
    target_duration = seconds if (seconds is not None and seconds > 0.0) else max_duration
    
    # Cap by max_duration
    if max_duration > 0.0:
        target_duration = min(target_duration, max_duration)

    if target_duration > 0.0:
        target_samples = int(round(target_duration * sample_rate))
        curr_samples = waveform.shape[-1]
        if curr_samples > target_samples:
            waveform = waveform[..., :target_samples]
        elif curr_samples < target_samples:
            # Pad with silence if shorter than generated prompt duration
            pad_amount = target_samples - curr_samples
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))

    # 3. Adjust batch size if needed
    if waveform.shape[0] != batch_size and batch_size > 1:
        waveform = waveform.repeat(batch_size, 1, 1)

    # 4. Encode audio waveform (convert [B, C, T] -> [B, T, C] for VAE encoder)
    latent_samples = vae.encode(waveform.movedim(1, -1))

    # 5. Format latent dictionary with audio & KSampler specifications
    latent_dict = {
        "samples": latent_samples,
        "type": "audio",
        "downscale_ratio_temporal": downscale_ratio,
    }
    return latent_dict


# ---------------------------------------------------------
# 1. Modern ComfyUI API Node Definition
# ---------------------------------------------------------
if MODERN_API:
    class VAEAudioEncodeWithSeconds(IO.ComfyNode):
        @classmethod
        def define_schema(cls):
            return IO.Schema(
                node_id="VAEAudioEncodeWithSeconds",
                search_aliases=["vae audio encode with seconds", "audio encode with seconds", "vae audio encode", "audio vae encode"],
                display_name="VAE Audio Encode with Seconds",
                category="audio",
                inputs=[
                    IO.Audio.Input("audio", tooltip="Input audio waveform to encode into latent space."),
                    IO.Vae.Input("vae", tooltip="Audio VAE model."),
                    IO.Float.Input(
                        "seconds",
                        default=0.0,
                        min=0.0,
                        max=900.0,
                        step=0.04,
                        tooltip="Duration passed from the 'seconds' output of a music generation node (e.g. Generate Music). If set to 0.0, uses max_duration or full audio length.",
                    ),
                    IO.Float.Input(
                        "max_duration",
                        default=360.0,
                        min=0.04,
                        max=900.0,
                        step=0.04,
                        tooltip="Maximum duration in seconds. Generation can stop earlier depending on prompt budget.",
                    ),
                    IO.Int.Input(
                        "batch_size",
                        default=1,
                        min=1,
                        max=64,
                        tooltip="Batch size for the output latent.",
                    ),
                ],
                outputs=[IO.Latent.Output()],
            )

        @classmethod
        def execute(cls, vae, audio, seconds=0.0, max_duration=360.0, batch_size=1) -> IO.NodeOutput:
            latent_dict = encode_vae_audio(
                vae=vae,
                audio=audio,
                seconds=seconds,
                max_duration=max_duration,
                batch_size=batch_size,
            )
            return IO.NodeOutput(latent_dict)


# ---------------------------------------------------------
# 2. Classic ComfyUI Node Definition (for universal compatibility)
# ---------------------------------------------------------
class VAEAudioEncodeWithSecondsClassic:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "vae": ("VAE",),
                "max_duration": (
                    "FLOAT",
                    {
                        "default": 360.0,
                        "min": 0.04,
                        "max": 900.0,
                        "step": 0.04,
                        "tooltip": "Maximum duration in seconds. Automatically capped for long prompts.",
                    },
                ),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
            },
            "optional": {
                "seconds": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 900.0,
                        "step": 0.04,
                        "forceInput": True,
                        "tooltip": "Connect to the 'seconds' output from a music generation node (e.g. Generate Music).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "encode"
    CATEGORY = "audio"

    def encode(self, vae, audio, max_duration=360.0, batch_size=1, seconds=0.0):
        latent_dict = encode_vae_audio(
            vae=vae,
            audio=audio,
            seconds=seconds,
            max_duration=max_duration,
            batch_size=batch_size,
        )
        return (latent_dict,)


NODE_CLASS_MAPPINGS = {
    "VAEAudioEncodeWithSeconds": VAEAudioEncodeWithSecondsClassic,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VAEAudioEncodeWithSeconds": "VAE Audio Encode with Seconds",
}
