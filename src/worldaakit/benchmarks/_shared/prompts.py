"""Formatting of inline options and ordered media references in question manifests."""

import re

CHOICE = "Return only the letter of the correct option."
SHORT_ANSWER = "Return only the short answer or numeric value, without explanation."


def option_text(options):
    if isinstance(options, str):
        return options
    if isinstance(options[0], dict):
        return "\n".join(f"{item['choice_id']}: {item['choice']}" for item in options)
    return "\n".join(
        str(item) if re.match(r"^\s*[A-H][.):]", str(item)) else f"{chr(65 + index)}. {item}"
        for index, item in enumerate(options)
    )


def media_reference(item, *, frame_labels):
    return {"type": item["type"], "index": item["index"], "frame_labels": frame_labels}


def legacy_content(question, instruction):
    content = []
    media = question["media"]
    parts = re.split(r"(<image>|<video>)", question["question"])
    if len(parts) > 1:
        cursor = 0
        for part in parts:
            if part in {"<image>", "<video>"}:
                if cursor >= len(media):
                    raise ValueError("Prompt/media placeholder count mismatch")
                content.append(media_reference(media[cursor], frame_labels=True))
                cursor += 1
            elif part:
                content.append({"type": "text", "text": part})
        if cursor != len(media):
            raise ValueError("Unused interleaved media inputs")
    else:
        for index, item in enumerate(media, 1):
            content.append({"type": "text", "text": f"{item['type'].title()} {index}:"})
            content.append(media_reference(item, frame_labels=True))
        content.append({"type": "text", "text": question["question"]})
    if question["options"]:
        content.append({"type": "text", "text": "Options:\n" + option_text(question["options"])})
    content.append({"type": "text", "text": instruction})
    return content
