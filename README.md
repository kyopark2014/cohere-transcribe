# Cohere Transcribe 2 on EC2

Cohere Transcribe 2(오픈 웨이트 ASR)를 AWS EC2 `g6.xlarge`(NVIDIA L4 24GB) 한 대에 vLLM으로 올리고,
OpenAI 호환 `/v1/audio/transcriptions` API로 테스트하는 프로젝트입니다.

## 목차

1. [모델 조사](#모델-조사)
2. [한국어 지원](#한국어-지원)
3. [EC2 인스턴스 선택](#ec2-인스턴스-선택)
4. [빠른 시작](#빠른-시작)
5. [테스트](#테스트)
6. [테스트 결과](#테스트-결과)
7. [구성](#구성)
8. [보안과 비용](#보안과-비용)
9. [문제 해결](#문제-해결)
10. [검증 상태](#검증-상태)
11. [참고 자료](#참고-자료)

## 모델 조사

Cohere와 Cohere Labs가 공개한 음성 인식(ASR) 모델입니다. 2026년 3월의 `cohere-transcribe-03-2026` 후속이고 라이선스는 Apache 2.0입니다.

| 항목 | Transcribe 2 | Transcribe 2 Nano |
|---|---|---|
| 모델 ID | `CohereLabs/cohere-transcribe-2.0` | `CohereLabs/cohere-transcribe-2.0-nano` |
| vLLM용 저장소 | `CohereLabs/cohere-transcribe-2.0-vllm` | (모델 카드 확인) |
| 파라미터 | 약 2B | 450M |
| 구조 | FastConformer 인코더 + Transformer 디코더 | 동일 |
| 단어 타임스탬프 / 언어 자동 감지 | 지원 | 지원 |

주요 기능은 다음과 같습니다.

- 단어 단위 타임스탬프와 forced alignment(별도 정렬 모델 없이 같은 인코더 사용)
- `language` 지정 또는 자동 감지
- `verbatim`(군더더기 포함, 기본값) / `clean` 받아쓰기 모드
- 35초보다 긴 오디오는 조용한 지점에서 자동 분할 후 재결합

모델 카드(Cohere 자체 평가) 기준 수치는 다음과 같습니다.

| 지표 | Transcribe 2 | Nano | 03-2026 |
|---|---:|---:|---:|
| Open ASR Leaderboard 영어 WER (%) | 4.97 | 5.77 | 6.72 |
| FLEURS 14개 언어 평균 (zh/ja/ko는 CER, %) | 2.99 | 4.51 | 5.33 |
| SwitchLingua 코드 스위칭 (%) | 7.05 | 14.91 | 17.31 |
| vLLM, H100 1장, 긴 오디오 RTFx | 4,310 | 8,120 | 2,735 |

### 한계

- 네이티브 스트리밍이 없습니다. 오프라인 처리이고, vLLM은 VAD로 분할한 WebSocket 스트리밍을 지원합니다.
- 프롬프트와 사용자 어휘 사전을 지원하지 않습니다. 조절 수단은 언어와 transcript 모드뿐입니다.
- 화자 분리(diarization)가 없습니다.
- 단어 타임스탬프는 영어, 프랑스어, 네덜란드어에서만 평가됐습니다. **한국어 타임스탬프 정확도는 검증되지 않았습니다.** vLLM에서는 80ms 해상도입니다.

## 한국어 지원

**지원합니다.** 학습 대상 14개 언어에 한국어(`ko`)가 포함됩니다.

지원 언어: `ar` `de` `el` `en` `es` `fr` `it` `ja` `ko` `nl` `pl` `pt` `vi` `zh`

- 한국어는 WER 대신 **CER**로 평가합니다. FLEURS 14개 언어 평균은 위 표와 같지만 **한국어 단독 수치는 모델 카드에서 확인하지 못했습니다.**
- **4초 미만 클립**은 `language=ko`를 직접 지정하세요. 자동 감지는 4초 이상에서는 명시 지정과 거의 같지만, 짧은 클립에서는 오류율이 올라갑니다.
- VAD로 나눌 때는 4초 미만 조각을 합치는 편이 좋습니다.
- 한국어와 영어가 섞인 발화가 많으면 Nano 대신 2B를 쓰세요. SwitchLingua 오류율이 Nano는 14.91%, 2B는 7.05%입니다.
- 고유명사와 전문 용어는 어휘 사전으로 보정할 수 없으므로 직접 평가해 보세요. `test_asr.py --expected`로 CER을 잴 수 있습니다.

## EC2 인스턴스 선택

가중치는 bf16 기준 2B 약 4GB, Nano 약 1GB라서 24GB GPU 한 장이면 충분합니다. 기본값은 **g6.xlarge**이고, 기본은 On-Demand입니다. 용량이 부족하면 `--spot`으로 Spot을 쓸 수 있습니다(아래 [Spot 사용](#spot-사용) 참고).

| 인스턴스 | GPU | 용도 |
|---|---|---|
| **g6.xlarge (기본)** | L4 24GB | 효율과 가격의 균형 |
| g5.xlarge | A10G 24GB | 호환성 대안 (`--instance-type g5.xlarge`) |
| g6e.xlarge ~ | L40S 48GB | 대량 배치 (`--instance-type g6e.xlarge`) |
| g4dn.xlarge | T4 16GB | bf16 미지원, 비추천 |

가격은 리전과 시점에 따라 달라 이 문서에 적지 않습니다. 설치 전에 AWS 가격 페이지에서 확인하세요.

## 빠른 시작

### 준비물

- Python 3.10+ 와 `pip install -r requirements.txt` (boto3)
- Node.js 22+ (CDK 실행용)
- AWS 자격 증명, 그리고 대상 리전에서 **G/VT 계열 On-Demand vCPU 쿼터 4 이상** (g6.xlarge는 vCPU 4개)

### 설치

```bash
python installer.py                                 # ap-northeast-2, g6.xlarge
python installer.py --region us-east-1              # 다른 리전
python installer.py --instance-type g5.xlarge       # 다른 인스턴스
python installer.py --allowed-cidr 203.0.113.10/32  # 접속 허용 IP 직접 지정
```

### Spot 사용

```bash
python installer.py --region us-west-2 --spot                  # Spot (one-time, 중단 시 terminate)
python installer.py --spot --spot-max-price 0.5                # 상한 가격($/hr) 지정
```

- On-Demand 용량이 부족할 때 Spot으로 확보되는 경우가 있습니다. 실제로 us-west-2에서 g6.xlarge On-Demand는 2b, 2a에서 용량 부족으로 실패했고, Spot은 2c에서 확보됐습니다.
- Spot은 AWS가 회수하면 인스턴스가 사라집니다(`terminate`). 이 프로젝트는 테스트용이므로 중단되면 `python installer.py --spot`으로 다시 설치하세요.
- 용량 부족 시 설치 스크립트가 다른 AZ로 재시도합니다. 한 AZ만 쓰려면 `--availability-zone`과 `--lock-az`를 함께 지정하세요.
- 용량 여유는 `aws ec2 get-spot-placement-scores`로 가늠할 수 있습니다. 점수는 Spot 기준 간접 지표이며 On-Demand 용량을 보장하지 않습니다.

### 설치 과정

설치 스크립트가 하는 일은 다음과 같습니다.

1. 현재 계정과 리전을 확인하고, 이 머신의 공인 IP를 `/32`로 허용 대상에 넣습니다. 감지에 실패하면 중단합니다.
2. CDK 부트스트랩이 없으면 실행합니다.
3. 해당 인스턴스 타입을 실제로 제공하는 AZ만 골라 순서대로 배포합니다. 용량 부족이면 다음 AZ로 재시도합니다.
4. 스택 출력(IP, URL)과 **자동 생성된 API 키**를 `config.json`에 저장합니다.
5. vLLM이 `/v1/models`에 응답할 때까지 대기합니다. 첫 기동은 이미지와 모델 다운로드로 5~15분 걸립니다.

### 삭제

```bash
python uninstaller.py --yes
```

CloudFormation 스택(EC2, 보안 그룹, IAM 역할)을 삭제하고 `config.json`의 배포 필드를 정리합니다. 공유 자원인 `CDKToolkit` 스택은 지우지 않습니다.

## 테스트

```bash
python test_asr.py --health                                   # 서버 상태 확인
python test_asr.py --audio sample.wav --language ko           # 한국어 지정
python test_asr.py --audio sample.wav                         # 언어 자동 감지
python test_asr.py --audio sample.wav --language ko \
    --expected "오늘 날씨가 정말 좋네요"                       # CER 계산
python test_asr.py --audio sample.wav --language ko --timestamps   # 단어 타임스탬프
python test_asr.py --audio sample.wav --language ko --repeat 5     # 지연/RTFx 측정
```

`curl`로 직접 호출할 수도 있습니다. 주소와 키는 `config.json`에 있습니다.

```bash
curl -s http://<PUBLIC_IP>:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer <API_KEY>" \
  -F model=cohere -F language=ko -F file=@sample.wav
```

## 테스트 결과

2026-12-15, us-west-2c의 g6.xlarge **Spot** 인스턴스에서 측정했습니다. 클라이언트는 한국의 Mac이라 지연에 대륙 간 네트워크 왕복이 포함됩니다. 음성은 macOS TTS(Yuna)로 만든 합성음입니다(`samples/texts.tsv`).

| 샘플 | 길이 | CER | 평균 지연 (n=3) | RTFx |
|---|---:|---:|---:|---:|
| 짧은 문장 | 1.8초 | 0.00% | 1.00초 | 1.8 |
| 뉴스체 | 8.3초 | 0.00% | 0.98초 | 8.5 |
| 기술 용어 | 5.5초 | 0.00% | 0.84초 | 6.6 |
| 한영 혼용 | 7.1초 | 0.00% | 1.01초 | 7.0 |

- 네 샘플 모두 정답과 일치했습니다. 한영 혼용 문장에서 `g6`, `vLLM`을 `G6`, `VLLM`으로 인식해 대소문자만 달랐고, CER은 대소문자를 구분하지 않아 0%입니다.
- 1.8초 클립도 `--language` 없이 한국어로 감지했습니다.
- `--timestamps`로 한국어 단어 단위 시각이 나왔습니다(예: `아마존 0.08–0.48`, `웹 0.48–0.8`). 모델 카드는 한국어 타임스탬프를 평가하지 않았다고 하므로, 정확도는 따로 검증한 것이 아닙니다.
- 지연은 오디오 길이와 거의 무관하게 약 1초였습니다. 요청당 고정 오버헤드가 크기 때문입니다.

### 이 결과의 한계

- **합성음입니다.** 깨끗한 TTS 음성이라 소음, 억양, 여러 화자, 전화 음질에서의 정확도를 보여 주지 않습니다. 실제 녹음으로 다시 측정하세요.
- 샘플이 4개뿐이라 통계적 의미는 없습니다.
- 긴 오디오, 동시 요청 처리량, `--max-num-seqs 64`의 적절성은 측정하지 않았습니다.
- 지연은 서버 내부 시간이 아니라 클라이언트 왕복 시간입니다.

## 구성

```
cohere-transcribe/
├── installer.py          # 설치: CDK 배포 + 대기 + config.json 작성
├── uninstaller.py        # 삭제: CloudFormation 스택 삭제
├── test_asr.py           # 테스트 클라이언트 (표준 라이브러리만 사용)
├── requirements.txt      # boto3
└── deploy/ec2/           # CDK 앱 (TypeScript)
    ├── lib/cohere-asr-stack.ts   # EC2, 보안 그룹, IAM 역할
    └── scripts/bootstrap.sh      # Docker + NVIDIA toolkit + vLLM 컨테이너 기동
```

- AMI: Deep Learning Base OSS Nvidia Driver GPU AMI (Amazon Linux 2023)
- 컨테이너: `vllm/vllm-openai:cohere-asr-v2`, 모델: `CohereLabs/cohere-transcribe-2.0-vllm`, 서빙 이름: `cohere`
- 접속: 퍼블릭 IP + 8000 포트. 관리용 셸은 SSM Session Manager를 쓰며 SSH 포트는 열지 않습니다.
- 루트 볼륨: gp3 100GB, 암호화

모델 카드의 vLLM 플래그(`--max-num-seqs 1024`, CUDA graph 1024 등)는 H100용 처리량 튜닝입니다. L4 24GB에서는 `--max-num-seqs 64`로 낮추고 나머지는 vLLM 기본값을 씁니다. 바꾸려면 `--max-num-seqs`를 쓰거나 `deploy/ec2/cdk.json`의 `serve_args`에 추가하세요.

## 보안과 비용

- API 포트는 설치한 머신의 IP만 허용하고, 추가로 **API 키(Bearer)**가 필요합니다. `0.0.0.0/0`은 `--allowed-cidr 0.0.0.0/0`으로 명시해야만 열립니다.
- 통신은 평문 HTTP입니다. 오디오와 API 키가 암호화되지 않으므로 민감한 음성은 보내지 마세요. 운영에서는 ALB와 ACM으로 TLS를 앞에 두세요.
- API 키는 EC2 user-data와 `config.json`(권한 600)에 저장됩니다. `config.json`은 `.gitignore`에 들어 있으니 커밋하지 마세요. 같은 계정에서 EC2 describe 권한이 있는 사람은 user-data를 읽을 수 있습니다.
- **인스턴스가 켜져 있는 동안 계속 과금됩니다.** 쓰지 않을 때는 `python uninstaller.py --yes`로 삭제하세요.

## 문제 해결

| 증상 | 확인 |
|---|---|
| `InsufficientInstanceCapacity` | 자동으로 다른 AZ를 시도합니다. 모두 실패하면 `--region`이나 `--instance-type`을 바꾸세요. |
| `VcpuLimitExceeded` | Service Quotas에서 "Running On-Demand G and VT instances" 한도를 올리세요. |
| 설치 후 대기가 시간 초과 | SSM으로 접속해 `docker logs -f cohere-asr`, `/var/log/cohere-asr-bootstrap.log`를 확인하세요. 첫 기동은 느립니다. |
| `401 / 403` | `config.json`의 `ec2.api_key`와 요청 헤더가 같은지 확인하세요. |
| 연결 거부, 시간 초과 | 공인 IP가 바뀌었을 수 있습니다. `python installer.py --allowed-cidr <새 IP>/32`로 갱신하세요. |
| 짧은 한국어 클립이 이상한 언어로 나옴 | `--language ko`를 지정하세요. |

## 검증 상태

- **확인됨:** us-west-2c의 g6.xlarge Spot 인스턴스에 실제로 배포했고, `vllm/vllm-openai:cohere-asr-v2` 이미지가 L4에서 기동해 `/v1/audio/transcriptions`가 동작했습니다. 한국어 합성음 4개를 모두 정확히 인식했습니다([테스트 결과](#테스트-결과)).
- **확인되지 않음:**
  - 실제 사람 녹음에서의 한국어 CER
  - 긴 오디오와 동시 요청 처리량 (모델 카드의 RTFx는 H100 기준이며 L4 수치는 없습니다)
  - On-Demand 배포: us-west-2a, 2b에서 용량 부족으로 실패해 성공한 적이 없습니다.
  - 서울 리전: 이 계정의 ap-northeast-2는 CDK 에셋 버킷이 삭제돼 있어 부트스트랩 복구 전에는 배포할 수 없습니다.

### 배포 중 겪은 문제

- 서울에서 `No bucket named 'cdk-hnb659fds-assets-...'`로 배포 실패 → CDKToolkit 스택은 있는데 에셋 버킷이 없는 상태였습니다. 다른 리전(us-west-2)을 썼습니다.
- On-Demand `InsufficientInstanceCapacity` → 용량 오류 문구를 재시도 조건에 맞게 고쳤고, Spot으로 배포했습니다.

## 참고 자료

- [Cohere Transcribe 2 블로그](https://cohere.com/blog/transcribe-2)
- [Cohere 문서](https://docs.cohere.com/docs/transcribe)
- [모델 카드: cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- [vLLM 서빙용 저장소](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm)
- [Nano 모델 카드](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
