from io import BytesIO

from PIL import Image, UnidentifiedImageError

from schemas import PhotoInfo

MAX_UPLOAD_BYTES = 3 * 1024 * 1024
MAX_PIXELS = 20_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class InvalidPhoto(ValueError):
    pass


class PhotoTooLarge(InvalidPhoto):
    pass


def inspect_photo(data: bytes) -> PhotoInfo:
    if not data:
        raise InvalidPhoto("empty_file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise PhotoTooLarge("file_too_large")
    try:
        with Image.open(BytesIO(data), formats=list(ALLOWED_FORMATS)) as img:
            width, height = img.size
            image_format = img.format
            if width * height > MAX_PIXELS:
                raise PhotoTooLarge("too_many_pixels")
            if getattr(img, "is_animated", False):
                raise InvalidPhoto("animated_image_not_supported")
            img.verify()
        # Verify the actual pixel data as well as the header.
        with Image.open(BytesIO(data), formats=list(ALLOWED_FORMATS)) as img:
            img.load()
    except InvalidPhoto:
        raise
    except Image.DecompressionBombError as exc:
        raise PhotoTooLarge("too_many_pixels") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidPhoto("invalid_or_unsupported_image") from exc

    if image_format not in ALLOWED_FORMATS:
        raise InvalidPhoto("invalid_or_unsupported_image")
    return PhotoInfo(
        format=image_format, width=width, height=height, bytes=len(data)
    )
