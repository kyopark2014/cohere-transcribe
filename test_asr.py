#!/usr/bin/env python3
"""배포된 Cohere Transcribe 2 (vLLM) 서버를 테스트합니다.

config.json (installer.py 가 생성)에서 접속 정보와 API 키를 읽고
`/v1/audio/transcriptions` 를 호출합니다. 표준 라이브러리만 사용합니다.

실행:
  python test_asr.py --audio sample.wav                       # 언어 자동 감지
  python test_asr.py --audio sample.wav --language ko         # 한국어 지정 (4초 미만 클립은 권장)
  python test_asr.py --audio sample.wav --language ko --expected "정답 문장"   # CER 계산
  python test_asr.py --audio a.wav b.mp3 --timestamps         # 단어 타임스탬프
  python test_asr.py --audio a.wav --repeat 5                 # 지연/RTFx 측정
  python test_asr.py --health                                 # 서버 상태만 확인
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config.json"
LANGUAGES = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"config 파일이 없습니다: {path} (먼저 python installer.py 를 실행하세요)")
    data = json.loads(path.read_text(encoding="utf-8"))
    ec2 = data.get("ec2") or {}
    if not ec2.get("base_url"):
        raise RuntimeError("config.json 에 ec2.base_url 이 없습니다. 설치되지 않았거나 삭제된 상태입니다.")
    return data


def multipart(fields: list[tuple[str, str]], file_field: str, file_path: Path) -> tuple[bytes, str]:
    """multipart/form-data 본문을 만든다. 값은 모두 인코딩되어 들어가므로 인젝션 문제가 없다."""
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
            f'filename="{file_path.name}"\r\nContent-Type: {ctype}\r\n\r\n'
        ).encode()
    )
    parts.append(file_path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def wav_duration(path: Path) -> float | None:
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError):
        return None


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    """공백·구두점을 제거한 문자 단위 오류율 (한국어는 WER 대신 CER)."""
    def norm(s: str) -> str:
        return "".join(ch for ch in s.lower() if ch.isalnum())
    r, h = norm(ref), norm(hyp)
    return edit_distance(r, h) / max(len(r), 1)


def transcribe(
    base_url: str, api_key: str, audio: Path, *, language: str | None, timestamps: bool, timeout: int
) -> tuple[dict[str, Any], float]:
    fields = [("model", "cohere")]
    if language:
        fields.append(("language", language))
    if timestamps:
        fields += [("response_format", "verbose_json"), ("timestamp_granularities[]", "word")]
    body, ctype = multipart(fields, "file", audio)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/audio/transcriptions",
        data=body,
        method="POST",
        headers={"Content-Type": ctype, "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    return result, time.perf_counter() - t0


def health(base_url: str, api_key: str) -> None:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {api_key}"}
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        models = [m.get("id") for m in json.loads(resp.read().decode("utf-8")).get("data", [])]
    print(f"서버 정상: models={models}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cohere Transcribe 2 ASR 테스트")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--audio", nargs="+", type=Path, help="오디오 파일 (wav/mp3/flac/m4a ...)")
    p.add_argument("--language", help="언어 코드 (ko, en, ja ...). 생략하면 자동 감지")
    p.add_argument("--expected", help="정답 문장. 주면 CER 을 계산 (오디오 1개일 때)")
    p.add_argument("--timestamps", action="store_true", help="단어 타임스탬프 요청 (verbose_json)")
    p.add_argument("--repeat", type=int, default=1, help="파일당 반복 횟수 (지연 측정용)")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--health", action="store_true", help="서버 상태만 확인")
    args = p.parse_args(argv)

    if args.language and args.language not in LANGUAGES:
        print(f"Error: 지원하지 않는 언어 코드 '{args.language}'. 지원: {sorted(LANGUAGES)}", file=sys.stderr)
        return 2
    if args.expected and (not args.audio or len(args.audio) != 1):
        print("Error: --expected 는 --audio 파일이 정확히 1개일 때만 쓸 수 있습니다.", file=sys.stderr)
        return 2
    if not args.health and not args.audio:
        p.error("--audio 또는 --health 가 필요합니다")

    try:
        cfg = load_config(args.config)
        base_url = cfg["ec2"]["base_url"]
        api_key = cfg["ec2"].get("api_key", "")

        health(base_url, api_key)
        if args.health:
            return 0

        failures = 0
        for audio in args.audio:
            if not audio.is_file():
                print(f"[SKIP] 파일 없음: {audio}")
                failures += 1
                continue
            dur = wav_duration(audio)
            if dur is not None and dur < 4 and not args.language:
                print(f"[주의] {audio.name}: {dur:.1f}초 클립은 자동 감지가 불안정할 수 있습니다. --language 를 지정하세요.")

            times: list[float] = []
            result: dict[str, Any] = {}
            for _ in range(max(args.repeat, 1)):
                result, elapsed = transcribe(
                    base_url, api_key, audio,
                    language=args.language, timestamps=args.timestamps, timeout=args.timeout,
                )
                times.append(elapsed)

            text = (result.get("text") or "").strip()
            print("-" * 60)
            print(f"file     : {audio}")
            print(f"language : {args.language or 'auto'}")
            print(f"text     : {text}")
            avg = sum(times) / len(times)
            line = f"latency  : avg {avg:.2f}s (n={len(times)}, min {min(times):.2f}s, max {max(times):.2f}s)"
            if dur:
                line += f"  | 오디오 {dur:.1f}s → RTFx {dur / avg:.1f}"
            print(line)
            if args.timestamps:
                for w in (result.get("words") or [])[:10]:
                    print(f"  {w.get('start'):>7} - {w.get('end'):<7} {w.get('word')}")
                if not result.get("words"):
                    print("  (응답에 words 가 없습니다)")
            if args.expected:
                print(f"CER      : {cer(args.expected, text) * 100:.2f}%  (정답: {args.expected})")
            if not text:
                print("[FAIL] 빈 transcript")
                failures += 1
        return 1 if failures else 0

    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        print(f"Error: HTTP {exc.code} — {detail}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
