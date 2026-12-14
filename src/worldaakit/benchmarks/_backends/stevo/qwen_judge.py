"""StEvo's local SGLang judge with native video input."""
from __future__ import annotations

import base64
import json
import io
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from worldaakit.api.chat import Reply
from worldaakit.options import Option
from worldaakit.runtime import Runtime
from ..._shared.chat_judges import ChatJudge


def qwen_video_body(model, prompt, media, kind, *, fps=1.0, max_pixels=200704):
    if kind == 'video':
        item = {'type': 'video_url', 'video_url': {'url': Path(media).resolve().as_uri()}}
    else:
        from PIL import Image

        with Image.open(media) as image:
            frame = image.convert('RGB')
            buffer = io.BytesIO()
            frame.save(buffer, format='PNG')
        encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
        item = {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{encoded}'}}
    text = {'type': 'text', 'text': prompt}
    content = [text, item] if kind == 'video' else [item, text]
    body = {'model': model, 'messages': [{'role': 'user', 'content': content}],
            'images_config': {'max_pixels': max_pixels}}
    if kind == 'video':
        body['video_config'] = {'fps': fps, 'min_frames': 2, 'max_frames': 1024,
                                'max_pixels': max_pixels, 'total_pixels': 1024 * max_pixels}
    return body


def validate_model_listing(listing, model, checkpoint):
    cards = [card for card in listing.get('data', []) if card.get('id') == model]
    if (len(cards) != 1 or not cards[0].get('root')
            or Path(cards[0]['root']).resolve() != Path(checkpoint).resolve()):
        raise ValueError('server model alias/checkpoint does not match the requested checkpoint')
    return cards[0]


class QwenNativeVideo(ChatJudge):
    id = "qwen-native-video-api"
    name = 'Qwen SGLang native video API'
    version = 'sglang-video-fps1-v2'
    options = {'model': Option(str, required=True),
               'base_url': Option(str, default='http://127.0.0.1:18038/v1'),
               'fps': Option((int, float), default=1.0),
               'max_pixels': Option(int, default=200704),
               'expected_checkpoint': Option(path=True, description='local checkpoint directory reported by the server')}
    runtime = Runtime(imports=("PIL",))
    concurrency = 4

    def start(self, context):
        super().start(context)
        self.served_model = None
        checkpoint = self.path('expected_checkpoint', required=False)
        if checkpoint is not None:
            url = self.option('base_url').rstrip('/')
            if urlsplit(url).hostname not in {'localhost', '127.0.0.1', '::1'}:
                raise ValueError('native video service must be on localhost and able to read local files')
            with build_opener(ProxyHandler({})).open(url + '/models', timeout=30) as response:
                listing = json.load(response)
            self.served_model = validate_model_listing(listing, self.options['model'], checkpoint)

    def complete(self, messages, parameters, request):
        del parameters, request
        url = self.option('base_url').rstrip('/')
        if urlsplit(url).hostname not in {'localhost', '127.0.0.1', '::1'}:
            raise ValueError('native video service must be on localhost and able to read local files')
        parts = messages[-1]['content']
        media = [p for p in parts if p['type'] in {'image', 'video'}]
        if len(media) > 1:
            raise ValueError('exactly one image or video is required')
        prompt = '\n'.join(p['text'] for p in parts if p['type'] == 'text')
        if media:
            item = media[0]
            body = qwen_video_body(self.options['model'], prompt, item['path'], item['type'],
                                   fps=self.option('fps'), max_pixels=self.option('max_pixels'))
        else:
            body = {"model": self.options["model"], "messages": [{"role": "user", "content": prompt}]}
        body["messages"][:0] = [m for m in messages[:-1] if m["role"] == "system"]
        req = Request(url + '/chat/completions', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
        opener = build_opener(ProxyHandler({}))
        earlier_responses = []
        for attempt in range(3):
            with opener.open(req, timeout=1800) as response:
                reply = json.load(response)
            if reply['choices'][0].get('finish_reason') != 'length' or attempt == 2:
                break
            earlier_responses.append(reply)
        choice = reply['choices'][0]
        if choice.get('finish_reason') != 'stop':
            raise ValueError('inference did not finish normally: ' + str(choice.get('finish_reason')))
        message = choice['message']
        text = message.get('content') or ''
        reasoning = message.get('reasoning_content') or message.get('reasoning')
        if reasoning:
            text = '<think>\n' + reasoning + '\n</think>\n' + text
        if not text.strip():
            raise ValueError('empty judge response')
        return Reply(text, usage=reply.get('usage', {}), provenance={'transport': 'sglang-native-video', 'fps': self.option('fps'),
                                            'earlier_responses': earlier_responses, 'served_model': getattr(self, 'served_model', None)})
