# ComfyUI-H3TED
![Example Screenshot](media/example_screenshot.png)

Timeline Editor (TED) for Minimax H3. An extensive modification based on ComfyUI-H3Studio by Peter Neill (ShootTheSound) [github.com/shootthesound/ComfyUI-H3Studio](https://github.com/shootthesound/ComfyUI-H3Studio "github.com/shootthesound/ComfyUI-H3Studio"), with additional features, some borrowed from other nodes and implementations mentioned in the Credits section.

Some of the additions are:

**H3-TED fork and Timeline Editor additions**

- Timeline editor and NLE-style tracks, reference categories and
  lanes, prompt clips, media assets/chips, prompt library and templates.
- Deterministic global prompt helpers, style-neutral wording and Style Lock.
- Official H3 base / Ref2VA prompt formatter, Preview Prompt Plan and lint.
- V2V restyle, Motion Transfer guide timeline, optional Motion Transfer v2 LoRA
  / TARA-H3 integration, LoRA Manager, guide trims/scales/fps/mute.
- Internal render progress/cancel controls, finishing-pass wiring (adapting
  the packs credited below), Motion Path tooling and auto-length.
- Seamless loop mode: circular-time integration, loop-aware decode and
  compatibility guards (adapted from darkshark9, credited below).
- Default example workflow (`H3_TED_example.json`) and local versioned maintenance of this fork.

The node appears in ComfyUI as **`ComfyUI H3-TED (Timeline Editor)`**.

### Requirements for additional features
The node itself doesn't need any additional dependencies or models, outside the ones needed by Minimax H3 itself, and thus bundled with ComfyUI (as of version 0.50.0). 

However a couple of additional features need an extra node and some models and Loras you can find below.

#### TARA

TARA options need the separate TARA-H3 Node:
https://github.com/alisson-anjos/TARA-H3

#### Motion Transfer Lora for Motion Transfer feature

Get it here:

https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/blob/main/loras/minimax_h3_motion_transfer_v2.0_ref2va_fro99.safetensors

Root here: https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/tree/main/loras

Place it in:
`ComfyUI/models/loras`

#### Temporal Upscaler for the De-smear feature

Get it here here:

https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x/tree/main

Get v3, though older versions are supported by the node (future versions might need node updates).

Place it in: 
`ComfyUI/models/h3_temporal_models`

### Scope

Still very WIP,  most of the features should (mostly) work.

I've basically made it for myself, so it only really covers what I intend to use. Though I'm open to adding more features and additions.

As the name says, it also only focuses on Timeline Editing. This means anything outside of that, like optimizations and turbo methods and such are a bit outside the scope. 

Those optimizations can usually be hooked in-between the Model Loader node and the connection to this node's model input, so they should be usable like that (like the Comfy Kitchen Attention node for example).

However, the node does at least provide a Lora Loader and manager section (mostly for the Motion Transfer Lora, but it can be used potentially for any other ones).

### Limitations
I'm not a programmer, I vibecoded all of this. Adding pull requests is objectively a security risk for everyone involved, so none enabled.

Node is provided as is.

### To-do

Write better Readme
Add more features
Fix bugs, etc.

## Credits

**Original node and foundation**

- **H3 Studio / H3 Director** — created by **Peter Neill**
  (ShootTheSound.com / UltrawideWallpapers.net), source at
  [github.com/shootthesound/ComfyUI-H3Studio](https://github.com/shootthesound/ComfyUI-H3Studio "github.com/shootthesound/ComfyUI-H3Studio"). 
  
  The director node, H3 timeline foundations, reference/keyframe handling and prompt formatting approach originate there. If you find the underlying work useful, consider supporting him directly through the methods on his Github's project pages. 

**External projects and assets**

- **Circular time / seamless loop** — method and adapted code from
  **darkshark9** ComfyUI-H3-Circular-Loop
 [github.com/darkshark9/ComfyUI-H3-Circular-Loop](https://github.com/darkshark9/ComfyUI-H3-Circular-Loop "github.com/darkshark9/ComfyUI-H3-Circular-Loop")
  MIT License, Copyright  (c) 2026 darkshark9. The experimental "layer shift" method and standalone nodes are not bundled; only the circular method needed for H3-TED's internal render is integrated in `h3_loop.py`.
- **Anime Cadence, Relay Hi-Res, Fast De-Rope, Res Cascade** — original
  implementation and approach by **tazmannner**: 
  [github.com/tazmannner/](https://github.com/tazmannner/ "github.com/tazmannner/").
  Adapted as H3-TED's optional internal finishing passes.
- **Motion Transfer v2.0 LoRA** —**Alissonerdx**, Hugging Face:
  [https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI](https://https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI "https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI").
- **De-Smear / temporal upscaler** — **BobMcoy**/MinimaxH3_Temporal_Upscaler4x
[https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x](https://https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x "https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x")
  (V1/V2/V3-A/V3-B drop-in checkpoints auto-detected; V3-A recommended),
  built on George0667's MiniMax_Temporal_Upscaler (CC BY-NC 4.0).
- **Motion context approach** — inspired by **HerrgottMargott**
 [github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite](https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite "github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite").
- **TARA-H3** — [github.com/alisson-anjos/TARA-H3](https://github.com/alisson-anjos/TARA-H3 "github.com/alisson-anjos/TARA-H3") (GPL-3.0, separate pack;
  not bundled).
- **MiniMax H3** — model and official prompt conventions by MiniMax.
- **DeepSeek V4.1 Flash 1214** — all code and implementations and testing and jing jing.

---

## License

MIT — see [LICENSE](LICENSE). Original H3 Studio portions retain their MIT
terms. Optional third-party components are licensed separately as noted above.
