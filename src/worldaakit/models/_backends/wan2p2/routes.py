"""Conditioning for Wan TI2V with Diffusers and the official Wan pipeline."""
import math

from worldaakit.models._shared.media import artifact_data
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO, TEXT_TO_VIDEO


BUCKETS = ((1248, 704), (704, 1248), (928, 928), (1088, 800))


def _output_size(
    width: int, height: int, area: int, divisor: int = 32, *, mode: str = "fit"
) -> tuple[int, int]:
    if mode not in {"fit", "floor"}:
        raise ValueError("resize_mode must be fit or floor")
    if width <= 0 or height <= 0 or area < divisor * divisor:
        raise ValueError("image dimensions and max_area must be positive")
    ratio = width / height
    ideal_width = math.sqrt(area * ratio)
    ideal_height = area / ideal_width
    rounded_width = int(ideal_width // divisor * divisor)
    rounded_height = int(ideal_height // divisor * divisor)
    if not rounded_width or not rounded_height:
        raise ValueError("image aspect ratio is too extreme for max_area")
    if mode == "floor":
        return rounded_width, rounded_height
    width_first = (rounded_width, int(area / rounded_width // divisor * divisor))
    height_first = (int(area / rounded_height // divisor * divisor), rounded_height)

    if not all((*width_first, *height_first)):
        raise ValueError("max_area is too small for the image aspect ratio")
    width_error = max(
        ratio / (width_first[0] / width_first[1]),
        (width_first[0] / width_first[1]) / ratio,
    )
    height_error = max(
        ratio / (height_first[0] / height_first[1]),
        (height_first[0] / height_first[1]) / ratio,
    )
    return width_first if width_error < height_error else height_first


class TextToVideo:
    protocol = TEXT_TO_VIDEO
    pipeline = "WanPipeline"
    checks = ()

    @staticmethod
    def diffusers_inputs(request, pipeline):
        return {"width": int(request.parameters.get("width", 1280)),
                "height": int(request.parameters.get("height", 704))}

    @staticmethod
    def native_inputs(request):
        return {"img": None, "max_area": int(request.parameters.get("max_area", 1280 * 704))}


class ImageToVideo:
    protocol = IMAGE_TEXT_TO_VIDEO
    pipeline = "WanImageToVideoPipeline"
    checks = ("from diffusers.pipelines.wan.pipeline_wan_i2v import basic_clean; basic_clean('preflight')",)

    @staticmethod
    def first_frame(request):
        from PIL import Image

        with Image.open(artifact_data(request, "image")) as source:
            return source.convert("RGB")

    @classmethod
    def diffusers_inputs(cls, request, pipeline):
        from PIL import Image, ImageOps

        image = cls.first_frame(request)
        p = request.parameters
        width, height = _output_size(
            image.width, image.height, int(p.get("max_area", 1280 * 704)),
            divisor=pipeline.vae_scale_factor_spatial * pipeline.transformer.config.patch_size[1],
            mode=p.get("resize_mode", "fit"),
        )
        return {"image": ImageOps.fit(image, (width, height), method=Image.Resampling.LANCZOS),
                "width": width, "height": height}

    @classmethod
    def native_inputs(cls, request):
        from PIL import Image, ImageOps

        image = cls.first_frame(request)
        p = request.parameters
        mode = p.get("image_preprocess", "bucket_fit")
        if mode == "native":
            width, height = int(p["width"]), int(p["height"])
            if width <= 0 or height <= 0:
                raise ValueError("native Wan output dimensions must be positive")
            return {"img": image, "size": (width, height), "max_area": width * height}
        if mode != "bucket_fit":
            raise ValueError("image_preprocess must be native or bucket_fit")
        ratio = image.width / image.height
        size = min(BUCKETS, key=lambda size: abs(math.log(ratio / (size[0] / size[1]))))
        return {"img": ImageOps.fit(image, size, method=Image.Resampling.LANCZOS), "max_area": size[0] * size[1]}


ROUTES = {"t2v": TextToVideo, "i2v": ImageToVideo}
