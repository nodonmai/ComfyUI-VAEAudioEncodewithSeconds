# ComfyUI-VAEAudioEncodewithSeconds

A simple node that lets you VAE Encode an audio file, in the latent format expected by music model pipelines (like YuE2) that also expect seconds information.

## Usage

Git clone into your ComfyUI Custom Nodes folder.

```
git clone https://github.com/nodonmai/ComfyUI-VAEAudioEncodewithSeconds
```

Restart ComfyUI if already open, or start it as normal.  

Doesn't require any additional dependencies, aside from the ones needed by the music models themselves.

## **Scope**

YuE2's VAE is both encode and decode, so it can actually do music2music diffusion alone (or any input sound really), without relying on ABC notation. However using a regular built-in ComfyUI VAE Encode node can fail, since it also requires an input for seconds.

  

This node provides that seconds input, and thus a compatible latent.

  

This also (potentially) works as a regular VAE Encode for most other music models. Tested with Stable Audio 3.
  

## Limitations

It doesn't do anything else aside a VAE Encode.

  

It also doesn't work on its own with ACE Flash V1, since its VAE doesn't natively have an encoder. Though it might work with third-party encoders, if those don't already have their own encoder nodes.


You will also need to provide that seconds info on your own. You can use an audio analyzer node that auto-detects it from your audio input, an Audio Loader node that also outputs duration, or connect a float node and type it manually.

## Credits

Gemini (whatever model was free like 6+ months ago lol, had this for a while but didn't have a way to upload).

YuE2 team and ComfyUI teams for their VAE nodes and implementations.  
  

## License

MIT
