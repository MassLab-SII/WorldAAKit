"""Input conditioning and media encoding for the Cosmos3 Diffusers contracts."""

from worldaakit.models._shared.media import artifact_data
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO, TEXT_TO_IMAGE, TEXT_TO_VIDEO


class TextToVideo:
    protocol = TEXT_TO_VIDEO
    requires_image = False
    output = ("video", "core.video", ".mp4", "video/mp4")

    @staticmethod
    def frame_count(parameters):
        return int(parameters.get("frames", 81))

    @staticmethod
    def condition(request):
        return {}

    @staticmethod
    def save(frames, path, fps):
        from diffusers.utils import export_to_video

        export_to_video(frames, str(path), fps=fps, macro_block_size=1)


class TextToImage(TextToVideo):
    protocol = TEXT_TO_IMAGE
    output = ("image", "core.image", ".png", "image/png")

    @staticmethod
    def frame_count(parameters):
        return 1

    @staticmethod
    def save(frames, path, fps):
        frames[0].save(path, format="PNG")


class ImageToVideo(TextToVideo):
    protocol = IMAGE_TEXT_TO_VIDEO
    requires_image = True

    @staticmethod
    def condition(request):
        from PIL import Image

        with Image.open(artifact_data(request, "image")) as source:
            return {"image": source.convert("RGB")}


ROUTES = {"t2i": TextToImage, "t2v": TextToVideo, "i2v": ImageToVideo}
