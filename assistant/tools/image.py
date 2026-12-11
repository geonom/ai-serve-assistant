"""Image tools through ai-serve's /v1/images (ai-serve-image's ComfyUI models): generate, edit, style transfer. All three are GPU-bound and async -- see
job_runner.py."""
from assistant.tools.registry import Context, Result, tool

# LoRA file names as reported by GET /v1/images/loras (e.g.
# "z-image-turbo/z-image-pen.safetensors"). ai-serve-image puts several of them
# together into a chain -- a LoRA of another architecture (wrong base model)
# doesn't load or produces garbage; ai-serve refuses one whose listing names
# another base model, a LoRA without that information is not checked.
_LORA_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "strength": {"type": "number"},
        },
        "required": ["name"],
    },
}


async def _check_lora_names(ctx: Context, loras: list[dict] | None) -> None:
    # Found live: the model sometimes used a short label (e.g.
    # "Coloring-Book-LoRA") instead of the exact file name from
    # image.list_loras -- the old ComfyUI job API only refused that with an
    # expensive, unclear 500 (AFTER GPU time was already spent). This check
    # runs BEFORE the actual call and gives a cheap, clear, correctable error
    # at once for an unknown name.
    if not loras:
        return
    available = await ctx.media.list_loras()
    valid_names = {entry["name"] for entry in available}
    unknown = [l["name"] for l in loras if l["name"] not in valid_names]
    if unknown:
        raise ValueError(
            f"Unknown LoRA file(s): {', '.join(unknown)}. Call image.list_loras first "
            "and use one of the file names given there exactly -- no "
            "short label or paraphrase."
        )


@tool(
    name="image.generate",
    description=(
        "Generates a picture from a description, optionally with one or more LoRAs. To "
        "update a picture generated EARLIER BY YOU with this tool (never an "
        "uploaded one!), additionally give update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "prompt": {"type": "string"},
            "loras": _LORA_SCHEMA,
            "update_file_id": {"type": "string"},
        },
        "required": ["title", "prompt"],
    },
    role="editor",
    writes=True,
    resource="gpu:image",
    duration_s=40,
    label="Generate picture",
    history="Generating picture …",
)
async def generate(
    ctx: Context, title: str, prompt: str, loras: list[dict] | None = None,
    update_file_id: str | None = None,
) -> Result:
    await _check_lora_names(ctx, loras)
    picture = await ctx.media.generate_image(prompt, loras=loras, progress=ctx.report)
    if update_file_id:
        stored = ctx.storage.update(update_file_id, content=picture, mime="image/png")
        summary = f'Picture "{title}" updated'
    else:
        stored = ctx.storage.new_file(
            ctx.project_id,
            path="",
            name=ctx.unique_name(title, ".png"),
            content=picture,
            origin="generated",
            mime="image/png",
        )
        summary = f'Picture "{title}" generated'
    return Result(artifacts=[stored], summary=summary)


@tool(
    name="image.edit",
    description=(
        "Edits an existing picture in the project by a text instruction (e.g. colour, "
        "mood, artistic style), optionally with additional LoRAs. The right "
        "tool for 'apply a style' or 'make the picture ... -like' when there is NO "
        "second reference picture for it -- only with a real second picture as the "
        "style template is image.style_transfer the fitting choice. When a diagram/chart with "
        "text/figures is stylised, explicitly add to the prompt that title, axis values "
        "and labels must stay exact and legible -- image editing models "
        "otherwise change text unintentionally more often. To update again a picture generated "
        "EARLIER BY YOU with an image tool (never an uploaded one!), additionally "
        "give update_file_id -- independent of the source picture's file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "file_id": {"type": "string"},
            "prompt": {"type": "string"},
            "loras": _LORA_SCHEMA,
            "update_file_id": {"type": "string"},
        },
        "required": ["title", "file_id", "prompt"],
    },
    role="editor",
    writes=True,
    resource="gpu:image",
    duration_s=40,
    label="Edit picture",
    history="Editing picture …",
)
async def edit(
    ctx: Context, title: str, file_id: str, prompt: str, loras: list[dict] | None = None,
    update_file_id: str | None = None,
) -> Result:
    await _check_lora_names(ctx, loras)
    original = ctx.storage.read_content(file_id)
    picture = await ctx.media.edit_image(original, prompt, loras=loras, progress=ctx.report)
    if update_file_id:
        stored = ctx.storage.update(update_file_id, content=picture, mime="image/png")
        summary = f'Picture "{title}" edited again'
    else:
        stored = ctx.storage.new_file(
            ctx.project_id,
            path="",
            name=ctx.unique_name(title, ".png"),
            content=picture,
            origin="generated",
            mime="image/png",
        )
        summary = f'Picture "{title}" edited'
    return Result(artifacts=[stored], summary=summary)


@tool(
    name="image.style_transfer",
    description=(
        "Transfers the style of a REAL, already existing second picture (style_file_id) "
        "onto a content picture, optionally with additional LoRAs. Both file ids must "
        "be files that actually exist in the project -- never put in an invented "
        "ID. If there is no second picture as the style template, only a "
        "text description of the wanted style, image.edit is right instead. To "
        "update a picture generated EARLIER BY YOU with an image tool (never "
        "an uploaded one!), additionally give update_file_id."
    ),
    schema={
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "content_file_id": {"type": "string"},
            "style_file_id": {"type": "string"},
            "prompt": {"type": "string"},
            "loras": _LORA_SCHEMA,
            "update_file_id": {"type": "string"},
        },
        "required": ["title", "content_file_id", "style_file_id"],
    },
    role="editor",
    writes=True,
    resource="gpu:image",
    duration_s=40,
    label="Apply style transfer",
    history="Transferring style …",
)
async def style_transfer(
    ctx: Context,
    title: str,
    content_file_id: str,
    style_file_id: str,
    prompt: str = "",
    loras: list[dict] | None = None,
    update_file_id: str | None = None,
) -> Result:
    await _check_lora_names(ctx, loras)
    content_image = ctx.storage.read_content(content_file_id)
    style_image = ctx.storage.read_content(style_file_id)
    picture = await ctx.media.style_transfer(
        content_image, style_image, prompt=prompt or None, loras=loras, progress=ctx.report
    )
    if update_file_id:
        stored = ctx.storage.update(update_file_id, content=picture, mime="image/png")
        summary = f'Style transfer "{title}" updated'
    else:
        stored = ctx.storage.new_file(
            ctx.project_id,
            path="",
            name=ctx.unique_name(title, ".png"),
            content=picture,
            origin="generated",
            mime="image/png",
        )
        summary = f'Style transfer "{title}" created'
    return Result(artifacts=[stored], summary=summary)


@tool(
    name="image.analyze",
    description="Answers a question about an existing picture in the project (e.g. reading values off a chart).",
    schema={
        "type": "object",
        "properties": {
            "file_id": {"type": "string"},
            "question": {"type": "string"},
        },
        "required": ["file_id", "question"],
    },
    role="reader",
    writes=False,
    resource="gpu:vision",
    duration_s=10,
    label="Analyze picture",
    history="Looking at the picture …",
)
async def analyze(ctx: Context, file_id: str, question: str) -> Result:
    picture = ctx.storage.read_content(file_id)
    answer = await ctx.media.describe_image(picture, question)
    return Result(data={"answer": answer}, summary="Picture analyzed")


@tool(
    name="image.list_loras",
    description=(
        "Lists the actually available LoRA files for image.generate/edit/"
        "style_transfer (exact file name, as it must be used as 'name' in the loras "
        "argument). Use this tool when available LoRA options are asked about, "
        "instead of guessing names. If the goal refers to a particular "
        "base model/family (e.g. 'all LoRAs of z-image-turbo'), set "
        "base_model to the EXACT base_model value (e.g. 'z-image-turbo') -- that filters "
        "reliably instead of having to search the list yourself (found live: searching "
        "it yourself sometimes picked wrong entries of another architecture)."
    ),
    schema={
        "type": "object",
        "properties": {"base_model": {"type": "string"}},
    },
    role="reader",
    writes=False,
    resource="none",
    duration_s=3,
    label="LoRA list",
    history="Asking for available LoRAs …",
)
async def list_loras(ctx: Context, base_model: str | None = None) -> Result:
    loras = await ctx.media.list_loras()
    if base_model:
        loras = [entry for entry in loras if entry.get("base_model") == base_model]
    summary = f"{len(loras)} LoRA(s) available"
    if base_model:
        summary += f" for base model '{base_model}'"
    return Result(data={"loras": loras}, summary=summary)
