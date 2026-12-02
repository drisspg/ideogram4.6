# Prompting Guide

Ideogram 4.6 dev understands plain natural-language prompts, but it gives its best
results with **structured JSON captions** (represented as string type). A JSON
object that follows the caption schema gives you controllability, spatial
layout, and style fidelity.

There are two caption formats, one per task:

| Task | Prompt describes | Caption format |
| :--- | :--- | :--- |
| Text-to-image (no reference images) | The image to generate | [JSON caption](#json-caption-schema) |
| Image-to-image (one or more reference images) | The edit to make to the reference images | [Instruction caption](#prompting-with-reference-images) |

You don't have to write either by hand: a [magic prompt](#magic-prompt) turns a
plain prompt into the right caption for the task.

## Plain-text vs. JSON prompts

You can pass a natural-language prompt straight to the model, with no magic
prompt, and it will work:

```python
images = pipe("a golden retriever riding a skateboard down a sunny sidewalk", ...)
```

Results are better with a structured caption, so we recommend running plain
prompts through a [magic prompt](#magic-prompt) first, or writing the caption
yourself. The pipeline checks any prompt that is a JSON object against the
caption schema and passes natural-language prompts through unchecked.

The sampling parameters come from a named preset in `ideogram4.PRESETS_4_6` (the same
one `run_inference.py` exposes via `--sampler-preset`), unpacked into the
`pipe()` call:

```python
import json
from ideogram4 import PRESETS_4_6

caption = {
  "high_level_description": "A golden retriever riding a skateboard down a sunny sidewalk.",
  "style_description": {
    "aesthetics": "warm, playful, vibrant",
    "lighting": "bright afternoon sunlight, long soft shadows",
    "photo": "shallow depth of field, eye-level, 85mm lens",
    "medium": "photograph",
    "color_palette": ["#F5C542", "#87CEEB", "#4A4A4A", "#FFFFFF", "#2E8B57"]
  },
  "compositional_deconstruction": {
    "background": "A sun-drenched suburban sidewalk lined with green hedges and a white picket fence. Dappled light filters through overhead trees.",
    "elements": [
      {"type": "obj", "bbox": [200, 300, 800, 900], "desc": "A golden retriever with a fluffy coat, standing on a red skateboard with all four paws. Its tongue is out and ears are flapping in the wind."},
      {"type": "obj", "bbox": [250, 750, 750, 950], "desc": "A worn red skateboard with black wheels rolling along the concrete sidewalk."}
    ]
  }
}

preset = PRESETS_4_6["V4_6_TURBO_12"]
images = pipe(
  json.dumps(caption, separators=(",", ":"), ensure_ascii=False),
  height=1024,
  width=1024,
  num_steps=preset.num_steps,
  mu=preset.mu,
  std=preset.std,
  alpha=preset.alpha,
)
```

## Magic prompt

Writing these captions by hand is optional. *Magic prompt* uses an LLM to expand
a plain-text prompt into a full structured caption for you, so you get the
quality of a JSON prompt from a casual one. It is enabled by default in
`run_inference.py`, which uses the [local magic prompt](#local-magic-prompt-no-api-key)
(`qwen3-vl-lora`: Qwen3-VL with our magic-prompt LoRA, no API key). You can
also call it directly:

```python
from ideogram4 import PRESETS_4_6, Qwen3VlLoraMagicPrompt

magic = Qwen3VlLoraMagicPrompt.from_pipeline(pipe, "ideogram-ai/Ideogram-4.6-dev", seed=0)
caption = magic.expand("a golden retriever on a skateboard", aspect_ratio="1:1")
preset = PRESETS_4_6["V4_6_TURBO_12"]
images = pipe(
  caption,
  height=1024,
  width=1024,
  num_steps=preset.num_steps,
  mu=preset.mu,
  std=preset.std,
  alpha=preset.alpha,
)
```

### Text-to-image and image-to-image use different system prompts

Text-to-image and image-to-image are different jobs for the magic-prompt LLM, so
each has its own system prompt and its own output format:

| Task | System prompt | The LLM sees | Output |
| :--- | :--- | :--- | :--- |
| Text-to-image | `text_to_image_v1.txt` | Your prompt and the target aspect ratio | A [JSON caption](#json-caption-schema) describing the whole image |
| Image-to-image | `image_to_image_v1.txt` | Your prompt and the reference images | An [instruction caption](#prompting-with-reference-images) describing the edit |

Every magic prompt picks the system prompt for you: `expand()` takes the
reference images and uses the image-to-image prompt when there are any, and
the text-to-image prompt when there are none. Pass the same reference images,
in the same order, to `expand()` and to the pipeline:

```python
from PIL import Image

references = [Image.open("character.png")]
caption = magic.expand(
  "turn him into a bronze statue in a museum atrium",
  reference_images=references,
)
images = pipe(caption, reference_images=[references], ...)
```

### Hosted configurations

Besides the local LoRA, the package ships two hosted configurations, registered by name in
`ideogram4.MAGIC_PROMPTS` (the keys `run_inference.py` accepts via
`--magic-prompt-model`):

| Config class | Registry key | Backend | Text-to-image | Image-to-image |
| :--- | :--- | :--- | :---: | :---: |
| `ClaudeOpusMagicPromptV1` | `claude-opus-v1` | Claude Opus 5.5 through [OpenRouter](https://openrouter.ai) (reads `MAGIC_PROMPT_API_KEY`) | ✓ | ✓ |
| `GeminiFlashMagicPromptV1` | `gemini-flash-v1` | Gemini 3.8 Flash through [OpenRouter](https://openrouter.ai) (reads `MAGIC_PROMPT_API_KEY`) | ✓ | ✓ |

Both send the same open-source system prompts to their LLM and route between
text-to-image and image-to-image the same way. `gemini-flash-v1` is faster and
cheaper than `claude-opus-v1`. Neither is the default of
`run_inference.py`: that is the [local magic prompt](#local-magic-prompt-no-api-key). Get an OpenRouter key, export it as
`MAGIC_PROMPT_API_KEY`, and pick a configuration with `--magic-prompt-model`:

```bash
python run_inference.py \
  --prompt "an isometric illustration of a tiny city floating in the clouds" \
  --width 1024 --height 1024 \
  --output out.png \
  --magic-prompt-model gemini-flash-v1
```

With `--reference-image`, the same command uses the image-to-image system
prompt:

```bash
python run_inference.py \
  --prompt "turn him into a bronze statue in a museum atrium" \
  --reference-image character.png \
  --output out.png \
  --magic-prompt-model claude-opus-v1
```

Pass `--no-magic-prompt` to send your prompt to the model as written.

See the README's [CLI](../README.md#cli) section for the rest of the flags.

### Local magic prompt (no API key)

`Qwen3VlLoraMagicPrompt` (`--magic-prompt-model qwen3-vl-lora`, the default
of `run_inference.py`) expands the
prompt on your own machine. It attaches a magic-prompt LoRA to the Qwen3-VL text
encoder the pipeline has already loaded, so no second LLM is loaded, no key is
needed and nothing is sent out. The adapter is switched on only while the magic
prompt generates; the image model always reads the text encoder without it.

The adapter lives in the `magic_prompt_lora/` folder of the weights repo, with
the language-model head the pipeline does not load, the system prompts it was
trained with and its sampling settings. `run_inference.py` loads it from
`--weights-repo`; in Python, `Qwen3VlLoraMagicPrompt.from_pipeline` also takes
a local adapter directory.

```bash
python run_inference.py \
  --prompt "a poster for a bake sale that says 'Sweet Saturday'" \
  --width 1024 --height 1536 \
  --output out.png \
  --magic-prompt-model qwen3-vl-lora
```

```python
from ideogram4 import Qwen3VlLoraMagicPrompt

magic = Qwen3VlLoraMagicPrompt.from_pipeline(pipe, "ideogram-ai/Ideogram-4.6-dev", seed=0)
caption = magic.expand("a golden retriever on a skateboard", aspect_ratio="1:1")
```

What to expect:

- **Prompts are built the way the LoRA was trained.** Text-to-image takes two
  calls: the prompt is expanded into a brief, then the brief into the caption.
  Image-to-image shows the LLM the reference images and their aspect ratios.
- **Output is sampled.** `seed` makes it reproducible (`run_inference.py` passes
  `--seed`). If the LLM returns something that is not valid JSON, or runs to the
  token limit, `expand()` raises; try another seed.
- **It works with the quantized weights.** The fp8 and nf4 repos carry the
  same `magic_prompt_lora/` folder, so the command is the same with
  `--weights-repo` pointing at one of them.

- **It is slower than a server.** It generates one token at a time with
  `transformers`, and a caption is several hundred tokens. Its advantage is
  GPU memory: it reuses the text encoder the pipeline has already loaded, so
  no second copy of the LLM is held. If you can spare the memory for one,
  run the magic prompt on a separate server instead.

#### Faster: magic prompt on a separate server

This is the preferred way to run the magic prompt. Token-by-token generation in
`transformers` is the bottleneck, and an inference server such as
[vLLM](https://docs.vllm.ai) removes it. The server runs stock
[Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) with
our LoRA loaded as an adapter, and `run_inference.py` sends it the same requests
it would run locally. This also keeps the LLM off the GPU that generates
images, and one server can expand prompts for many image workers. The cost is
a second copy of the LLM in GPU memory.

1. Download the adapter (the `magic_prompt_lora/` folder of the weights repo):

   ```bash
   hf download ideogram-ai/Ideogram-4.6-dev --include "magic_prompt_lora/*" \
     --local-dir ./Ideogram-4.6-dev
   ```

2. Serve Qwen3-VL with the adapter. With vLLM on an NVIDIA GPU:

   ```bash
   pip install vllm
   vllm serve Qwen/Qwen3-VL-8B-Instruct \
     --enable-lora --max-lora-rank 128 --enable-tower-connector-lora \
     --lora-modules magic-prompt-llm=./Ideogram-4.6-dev/magic_prompt_lora \
     --dtype bfloat16 \
     --max-model-len 16384 \
     --limit-mm-per-prompt '{"image": 8, "video": 0}' \
     --port 8000
   ```

   The adapter must be named `magic-prompt-llm`: that is the model
   `run_inference.py` asks for. (The server also answers under the base
   model's name, without the adapter.) `--enable-tower-connector-lora` is
   required because the LoRA also covers the vision encoder; without it vLLM
   applies only the language-model part and reads reference images less well.
   `--limit-mm-per-prompt` caps the reference images per request and
   `--max-model-len` leaves room for them (four 1024 px references and the
   caption take about 5,000 tokens). vLLM reserves most of the GPU's memory by
   default; pass `--gpu-memory-utilization` to leave room if the image model
   shares the GPU. On AMD GPUs use the `vllm/vllm-openai-rocm` Docker image
   with the same arguments.

3. Point `run_inference.py` at it:

   ```bash
   python run_inference.py \
     --prompt "put the jacket from image 2 on the model from image 1" \
     --reference-image model.png --reference-image jacket.png \
     --output out.png \
     --magic-prompt-model qwen3-vl-lora \
     --magic-prompt-url http://localhost:8000/v1
   ```

   In Python:

   ```python
   from ideogram4 import Qwen3VlLoraServerMagicPrompt, resolve_lora_dir

   magic = Qwen3VlLoraServerMagicPrompt(
     "http://localhost:8000/v1",
     resolve_lora_dir("ideogram-ai/Ideogram-4.6-dev", weights=False),
     seed=0,
   )
   caption = magic.expand("a golden retriever on a skateboard", aspect_ratio="1:1")
   ```

The client reads the system prompts and sampling settings from the weights
repo's `magic_prompt_lora/` folder and sends `temperature`, `top_p`,
`top_k`, `repetition_penalty` and `seed` with every request. Any
OpenAI-compatible server that accepts images as `data:` URLs and those sampling
fields should work, as long as it applies the LoRA to the vision encoder too;
we tested vLLM 0.34. Your prompt and reference images go
to that server, so nothing leaves your machine only if the server runs on it.
If the server needs a key (`vllm serve --api-key`), pass it with
`--magic-prompt-url-key`; your OpenRouter key is never sent to it.

Our magic-prompt system prompts are **open source** (they ship in
`src/ideogram4/magic_prompt_system_prompts/`), so you're also welcome to
construct the caption with any system prompt and LLM of your choosing.

**A few caveats:**

- The local LoRA (`qwen3-vl-lora`) is the default and the path we recommend:
  it was trained for these captions. The hosted configurations
  (`claude-opus-v1`, `gemini-flash-v1`) are supported alternatives. You're
  welcome to implement your own `MagicPrompt` configurations and/or drive a
  different LLM with our system prompts, but those paths aren't tested by us
  and quality may vary.
- The image-to-image system prompt answers with a suggested output aspect ratio
  (`target_canvas`) next to the instruction caption. Both configurations
  drop it: the output size is the `height` and `width` you give the pipeline,
  or the size of the first reference image when you give neither.
- The magic prompt shipped here is **not** the same magic prompt used in
  production at [Ideogram.ai](https://ideogram.ai) — results will differ from the
  hosted product.

## JSON caption schema

This is the text-to-image caption. (Image-to-image uses the
[instruction caption](#prompting-with-reference-images) instead.)
The schema below describes the exact structure the model expects, and matching it lets
the model generate closer to its full quality. Treat the "required" / "must" language
in the rest of this section as the format the [`CaptionVerifier`](../src/ideogram4/caption_verifier.py)
checks. The pipeline runs that check on every JSON prompt and raises a
`ValueError` when it fails; pass `raise_on_caption_issues=False`
(`--warn-on-caption-issues` on the CLI) to get a warning instead.

The full caption schema has three top-level fields:

1. `high_level_description` — optional string, but strongly recommended.
2. `style_description` — optional object.
3. `compositional_deconstruction` — **required** object.

`compositional_deconstruction` must always be present. Within it, both
`background` and `elements` are required.

### `high_level_description`

A one- or two-sentence summary of the entire image. Strongly recommended in every prompt.

```json
"high_level_description": "A medium-shot photograph of a barista pouring latte art in a cozy cafe."
```

### `style_description`

Controls the visual style, lighting, medium, and color palette.

`style_description` must contain **exactly one** of:

- `photo` — for photographic captions (paired with `medium: "photograph"`).
- `art_style` — for non-photographic captions (illustration, painting, 3D render, etc.).

`aesthetics`, `lighting`, and `medium` are also required when `style_description` is present. `color_palette` is optional.

**Key order is strict** and depends on which of `photo` / `art_style` is used:

| Caption type | Required key order |
| :----------- | :----------------- |
| Photo (uses `photo`) | `aesthetics`, `lighting`, `photo`, `medium`, `color_palette` |
| Non-photo (uses `art_style`) | `aesthetics`, `lighting`, `medium`, `art_style`, `color_palette` |

`color_palette` is the only field in this list that may be omitted; if it is included it must remain in the final position.

Field descriptions:

| Field | Type | Description |
| :---- | :--- | :---------- |
| `aesthetics` | string | Aesthetic keywords (e.g. "moody, cinematic, desaturated") |
| `lighting` | string | Lighting description (e.g. "golden hour, rim light, dramatic shadows") |
| `photo` | string | Camera/lens details for photographic outputs (e.g. "35mm, f/1.4, bokeh"). Use this OR `art_style`, not both. |
| `medium` | string | Medium type: `"photograph"`, `"illustration"`, `"3d_render"`, `"painting"`, `"graphic_design"`, etc. |
| `art_style` | string | Art style description for non-photo captions (e.g. "flat vector illustration, bold outlines"). Use this OR `photo`, not both. |
| `color_palette` | list[str] | Hex color codes that steer the image's dominant colors. Up to 16 entries. |

### `compositional_deconstruction`

Provides fine-grained spatial control over the image layout using bounding
boxes and per-element descriptions. Both fields below are required.

| Field | Type | Description |
| :---- | :--- | :---------- |
| `background` | string | Description of the background/environment (required) |
| `elements` | list[dict] | List of elements with optional bounding boxes (required) |

`background` must come before `elements`.

Each element in `elements` must follow a fixed **key order** depending on its
type. `bbox` and `color_palette` are optional within an element; if present they
must appear in the positions shown below.

| Type | Required key order |
| :--- | :----------------- |
| `"obj"` | `type`, `bbox`, `desc`, `color_palette` |
| `"text"` | `type`, `bbox`, `text`, `desc`, `color_palette` |

Field descriptions:

| Field | Type | Description |
| :---- | :--- | :---------- |
| `type` | string | `"obj"` for objects/subjects, `"text"` for in-image text |
| `bbox` | list[int] | `[y_min, x_min, y_max, x_max]` in normalized `0–1000` coordinates (origin at top-left). Optional. |
| `desc` | string | Detailed description of the element |
| `text` | string | (only for `type: "text"`) The literal text to render |
| `color_palette` | list[str] | Optional per-element palette. Up to 5 hex entries. |

**Key ordering matters.** The model expects a consistent key order, so
maintaining it improves generation quality. The pipeline runs
[`CaptionVerifier`](../src/ideogram4/caption_verifier.py) on every JSON prompt and
reports unknown keys, missing required keys, and out-of-order keys.

**Hex color format.** Colors in `color_palette` must be uppercase
`#RRGGBB` strings (e.g. `#1B1B2F`, not `#1b1b2f` or `#fff`).

**Encoding.** When serializing with Python's `json` module, pass
`separators=(",", ":")` and `ensure_ascii=False`.
`CaptionVerifier` warns when it detects `\uXXXX` escapes with no literal
non-ASCII characters in the raw text.

## Color palette conditioning

One of Ideogram 4.6 dev's distinctive features is **color palette control**. By
providing a `color_palette` array of hex colors in `style_description`, you
can steer the dominant colors of the generated image.

```json
"style_description": {
  "aesthetics": "moody, cinematic",
  "lighting": "low-key, deep shadows",
  "photo": "35mm, f/1.4",
  "medium": "photograph",
  "color_palette": ["#1B1B2F", "#162447", "#1F4068", "#E43F5A", "#F5F5F5"]
}
```

Tips for effective color palette use:

- **Up to 16 colors** in `style_description.color_palette` for the overall
  image palette, and **up to 5 colors** per element in
  `compositional_deconstruction.elements[*].color_palette`.
- **Include background colors** — if you want a dark background, include the
  dark hex in the palette.
- **Contrast pairs** — include both your highlight and shadow colors for more
  controlled lighting.
- **Uppercase hex only** — `#RRGGBB` form, no shorthand.

### Example: warm sunset palette

```json
{
  "high_level_description": "A lone sailboat on calm water at sunset.",
  "style_description": {
    "aesthetics": "serene, warm, golden hour",
    "lighting": "golden hour backlighting, warm atmospheric haze",
    "photo": "wide angle, f/8, long exposure",
    "medium": "photograph",
    "color_palette": ["#FF6B35", "#F7C59F", "#004E89", "#1A659E", "#2B2D42"]
  },
  "compositional_deconstruction": {
    "background": "A calm ocean stretching to a low horizon, sky washed in orange and pink with thin wisps of cloud.",
    "elements": [
      {"type": "obj", "desc": "A single sailboat with a white triangular sail, silhouetted against the setting sun."}
    ]
  }
}
```


### Example: corporate design palette

```json
{
  "high_level_description": "A clean, modern business card layout for a tech company.",
  "style_description": {
    "aesthetics": "minimal, professional, geometric",
    "lighting": "even, diffuse studio lighting",
    "medium": "graphic_design",
    "art_style": "flat vector design, generous whitespace, sans-serif typography",
    "color_palette": ["#FFFFFF", "#F0F0F0", "#333333", "#0066FF", "#00CC88"]
  },
  "compositional_deconstruction": {
    "background": "A solid off-white card surface with subtle paper texture.",
    "elements": [
      {"type": "text", "text": "ACME TECH", "desc": "Bold dark grey sans-serif company name across the upper third of the card."},
      {"type": "text", "text": "hello@acme.tech", "desc": "Small blue sans-serif contact email near the bottom of the card."}
    ]
  }
}
```



## Full example

```json
{
  "high_level_description": "A medium-shot photograph of Formula 1 driver Max Verstappen wearing his Red Bull Racing racing suit and cap, smiling as he holds his racing helmet and talks to a man in a white shirt and black vest at a race track.",
  "style_description": {
    "aesthetics": "saturated primary colors, rule of thirds, joyful and triumphant",
    "lighting": "overcast daylight, diffused, soft subtle shadows",
    "photo": "shallow depth of field, sharp focus, eye-level, telephoto",
    "medium": "photograph"
  },
  "compositional_deconstruction": {
    "background": "The background is an out-of-focus racing paddock or track environment. Several blurred figures are visible, including one in an orange shirt. A purple and white structure with a red 'F1' logo stands on the left. The scene is outdoors with daylight, though the sky is not visible.",
    "elements": [
      {"type": "obj", "bbox": [55, 642, 1000, 937], "desc": "An older man standing in profile, facing left toward Max Verstappen. He has grey hair and fair skin. He is wearing a white long-sleeved button-down shirt with a navy blue quilted vest over it. He has a slight smile."},
      {"type": "obj", "bbox": [34, 137, 1000, 617], "desc": "Max Verstappen, a fair-skinned male Formula 1 driver, positioned in the center. He is facing forward with a joyful expression and a slight smile. He wears a navy blue Red Bull Racing team uniform with numerous sponsor logos and a matching baseball cap with the number '1'. He is holding a white and red racing helmet in his hands. He has a silver watch on his left wrist."},
      {"type": "obj", "bbox": [422, 212, 792, 452], "desc": "Max Verstappen's racing helmet, held in front of his chest. It features a white, red, and yellow design with the Red Bull logo and the 'Player 0.0' branding. The visor is clear and open."},
      {"type": "text", "bbox": [657, 0, 755, 142], "text": "F1", "desc": "Large, stylized red logo on a black and purple background in the lower left."},
      {"type": "text", "bbox": [768, 0, 818, 147], "text": "Formula 1\nWorld Championship™", "desc": "Small white sans-serif text below the F1 logo on the left side."},
      {"type": "text", "bbox": [78, 447, 117, 510], "text": "ORACLE\nRed Bull\nRacing", "desc": "Very small white and orange logo on the front of the navy blue cap."},
      {"type": "text", "bbox": [78, 417, 120, 440], "text": "1", "desc": "Bold red numeral '1' on the front left side of the navy blue cap."},
      {"type": "text", "bbox": [332, 442, 363, 483], "text": "Red Bull", "desc": "Small yellow and red text logo on the collar of the uniform."},
      {"type": "text", "bbox": [373, 490, 423, 532], "text": "RAUCH", "desc": "Small yellow and blue logo on the right chest of the uniform."},
      {"type": "text", "bbox": [422, 473, 500, 532], "text": "BYBIT\nHONDA", "desc": "Medium-sized white sans-serif text on the right chest of the uniform."},
      {"type": "text", "bbox": [410, 203, 442, 257], "text": "RAUCH", "desc": "Small yellow logo on the left upper arm of the uniform."},
      {"type": "text", "bbox": [530, 448, 627, 510], "text": "Red Bull", "desc": "Medium red text logo on the right side of the torso, part of the Red Bull graphic."},
      {"type": "text", "bbox": [680, 417, 768, 523], "text": "Red Bull", "desc": "Large red text logo across the lower torso of the uniform."},
      {"type": "text", "bbox": [797, 475, 815, 518], "text": "MAX", "desc": "Small white text next to a Dutch flag on the belt area of the uniform."},
      {"type": "text", "bbox": [558, 317, 715, 355], "text": "Player 0.0", "desc": "Black sans-serif text on a white band on the racing helmet."},
      {"type": "text", "bbox": [560, 800, 582, 835], "text": "IA.COM", "desc": "Small blue sans-serif text on the right sleeve of the white shirt."}
    ]
  }
}
```

## Prompting with reference images

Image-to-image is prompted differently from text-to-image. A text-to-image
caption describes the whole image. With reference images, the prompt describes
**the edit**: what to change, and what to keep, relative to the references.

Reference images are **not** part of the prompt: they are passed separately, via
`--reference-image` on the CLI or the `reference_images` argument of
`Ideogram4_6Pipeline.__call__`. The prompt refers to them by position, as
"image 1", "image 2", and so on, in the order you pass them.

As with text-to-image, a natural-language edit request ("make it winter", "put
the dog from image 1 on the sofa from image 2") works on its own, and a
structured caption works better. The structured form is the **instruction
caption**, which the image-to-image [magic prompt](#magic-prompt) writes for
you.

### Instruction caption schema

An instruction caption is a JSON object with a single top-level key,
`instruction_caption`, holding five required fields in this order:

| Field | Type | Description |
| :---- | :--- | :---------- |
| `high_level_instruction` | string | One sentence stating how the output relates to the reference images |
| `content_change_instructions` | list[dict] | One entry per content change that was asked for |
| `content_that_stay_the_same` | list[dict] | Content carried over unchanged from a reference |
| `style_change_instructions` | list[dict] | Style changes that were asked for (lighting, colour, material, art style). May be empty. |
| `style_that_stay_the_same` | list[dict] | Style preserved from a reference. May be empty. |

Every list entry is an object with exactly two string keys, `type` then `desc`:

| Field | Description |
| :---- | :---------- |
| `type` | The kind of change or preserved element, e.g. `object_add`, `object_remove`, `character_reference:character_modify`, `text_reference:text_modify`, `background_variation`, `style_transfer`, `object_reference:object_same`, `background_reference`. The full list is in the image-to-image system prompt. |
| `desc` | What changes (or stays), written as a direct instruction, naming the reference image it comes from by number |

Tips for writing `desc`:

- **Name the image.** Introduce everything taken from a reference together with
  its image: "the man from image 2, wearing a tweed jacket", not "the man in
  the tweed jacket".
- **Describe only the edit that was asked for** in the change lists; everything
  else belongs in `content_that_stay_the_same`.
- **Be concrete.** Give colour and material for what you add ("a short-haired
  brown and white dog", not "a dog"), and state position in words (top-left,
  center, bottom-right, from the viewer's side). Instruction captions have no
  bounding boxes.
- **Quote text exactly**, in double quotation marks.
- **Name both ends of a style change**: "from brushed steel to pale oak".

The pipeline's [`CaptionVerifier`](../src/ideogram4/caption_verifier.py) checks
instruction captions too: required keys, key order, and entry shape.

### Example

```python
from PIL import Image

caption = {
  "instruction_caption": {
    "high_level_instruction": "The same golden retriever from image 1 on a sandy beach instead of the lawn",
    "content_change_instructions": [
      {"type": "background_variation", "desc": "Replace the green lawn behind the golden retriever from image 1 with a wide beach of pale sand, low blue-green surf across the top third of the frame, and a clear blue sky."}
    ],
    "content_that_stay_the_same": [
      {"type": "character_reference:character_same", "desc": "The golden retriever from image 1, sitting in the center of the frame, with its fluffy golden coat, red collar and open-mouthed expression."}
    ],
    "style_change_instructions": [
      {"type": "color_palette", "desc": "From the cool green shade of image 1 to warm, bright midday sunlight."}
    ],
    "style_that_stay_the_same": [
      {"type": "style_reference", "desc": "The shallow depth-of-field photographic look of image 1."}
    ]
  }
}

images = pipe(
  json.dumps(caption, separators=(",", ":"), ensure_ascii=False),
  reference_images=[[Image.open("dog.png")]],  # one list per prompt
  height=1024,
  width=1024,
  num_steps=preset.num_steps,  # preset = PRESETS_4_6["V4_6_TURBO_12"]
  mu=preset.mu,
  std=preset.std,
  alpha=preset.alpha,
)
```

Tips:

- Multiple references are supported (repeat `--reference-image`, or add more
  images to the inner list) within a total budget of 20480 reference tokens —
  see [inference.md](inference.md#reference-image-conditioning)
  for the exact size constraints.
- With no reference images, Ideogram 4.6 dev behaves as a plain text-to-image
  model.

## Safety filter

The inference code screens the prompt, any reference images, and the generated
image, and rejects requests that are flagged. See [safety.md](safety.md) for
details.

## Share what you make

We'd love to see what you create. Share your results, experiments, and
discoveries with the community, especially the unexpected ones: tag us on
social media or open a discussion on the repo.
