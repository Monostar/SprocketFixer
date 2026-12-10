# -*- coding: utf-8 -*-
"""Pixel-preserving image size optimization for SprocketFixer.

JPEG: remove only non-essential comment/Photoshop metadata segments before the
first scan. The compressed image stream, EXIF orientation and ICC profile are
kept byte-for-byte.
PNG: re-encode with maximum DEFLATE compression and verify decoded pixels
before replacing the output. No resizing or palette conversion is performed.
"""
import os
import shutil
import struct
from PIL import Image


def _jpeg_strip_safe_metadata(data):
    """Remove COM and Photoshop APP13 segments without touching JPEG scans."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise ValueError("不是有效的 JPEG 文件")

    out = bytearray(data[:2])
    pos = 2
    removed = 0

    while pos < len(data):
        if data[pos] != 0xFF:
            # We have reached entropy-coded data; preserve the rest verbatim.
            out.extend(data[pos:])
            break

        marker_start = pos
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        if pos >= len(data):
            out.extend(data[marker_start:])
            break

        marker = data[pos]
        pos += 1

        # Standalone markers have no length field.
        if marker in (0x01, *range(0xD0, 0xD9)):
            out.extend(data[marker_start:pos])
            continue

        if pos + 2 > len(data):
            raise ValueError("JPEG 文件结构不完整")
        segment_length = struct.unpack(">H", data[pos:pos + 2])[0]
        if segment_length < 2 or pos + segment_length > len(data):
            raise ValueError("JPEG 段长度无效")
        segment_end = pos + segment_length

        # APP13 is Photoshop/IPTC metadata; COM is a textual comment.
        # Keep EXIF (APP1), ICC (APP2), JFIF (APP0), Adobe (APP14), and all
        # coding/quantization tables to preserve orientation and color.
        if marker in (0xED, 0xFE):
            removed += segment_end - marker_start
        else:
            out.extend(data[marker_start:segment_end])

        pos = segment_end
        if marker == 0xDA:  # Start of Scan: remaining bytes are image data.
            out.extend(data[pos:])
            break

    return bytes(out), removed


def compress_image(source_path, output_path):
    """Compress one JPEG/PNG without changing its decoded pixel values.

    Returns a dict with input/output sizes and method.
    """
    ext = os.path.splitext(source_path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    if ext in (".jpg", ".jpeg"):
        with open(source_path, "rb") as f:
            original = f.read()
        optimized, removed = _jpeg_strip_safe_metadata(original)
        # Avoid writing a larger file; if no safe metadata exists, copy exactly.
        if len(optimized) >= len(original):
            shutil.copy2(source_path, output_path)
            method = "JPEG 图像数据原样保留（无可安全移除的元数据）"
        else:
            with open(output_path, "wb") as f:
                f.write(optimized)
            method = "JPEG 图像数据原样保留（清理非图像元数据）"
    elif ext == ".png":
        with Image.open(source_path) as image:
            image.load()
            original_pixels = image.copy()
            save_kwargs = {"format": "PNG", "optimize": True, "compress_level": 9}
            for key in ("icc_profile", "exif", "dpi", "transparency"):
                if key in image.info:
                    save_kwargs[key] = image.info[key]
            image.save(output_path, **save_kwargs)

        # Safety check: do not accept an output unless every decoded pixel
        # (including alpha) is identical to the source.
        with Image.open(output_path) as check:
            check.load()
            if check.size != original_pixels.size or check.mode != original_pixels.mode:
                os.remove(output_path)
                raise ValueError("PNG 压缩后的图像属性发生变化，已取消输出")
            if check.tobytes() != original_pixels.tobytes():
                os.remove(output_path)
                raise ValueError("PNG 压缩后的像素发生变化，已取消输出")

        if os.path.getsize(output_path) >= os.path.getsize(source_path):
            shutil.copy2(source_path, output_path)
            method = "PNG 原文件更小，已保留原文件"
        else:
            method = "PNG 无损重压缩"
    else:
        raise ValueError("目前仅支持 JPG/JPEG 和 PNG；其他格式不会被转换或重新编码")

    return {
        "input_size": os.path.getsize(source_path),
        "output_size": os.path.getsize(output_path),
        "method": method,
    }


def compress_batch(paths, output_dir):
    """Compress selected photos into a separate folder."""
    os.makedirs(output_dir, exist_ok=True)
    succeeded, failed = [], []
    for source in paths:
        stem, ext = os.path.splitext(os.path.basename(source))
        target = os.path.join(output_dir, stem + "_compressed" + ext)
        index = 2
        while os.path.exists(target):
            target = os.path.join(output_dir, f"{stem}_compressed_{index}{ext}")
            index += 1
        try:
            result = compress_image(source, target)
            succeeded.append((source, target, result))
        except Exception as exc:
            failed.append((source, str(exc)))
    return succeeded, failed
