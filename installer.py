#!/usr/bin/env python3
"""Cohere Transcribe 2 EC2 설치 스크립트.

deploy/ec2 CDK 로 g6.xlarge(L4 24GB) 한 대를 띄우고, vLLM 컨테이너
(`vllm/vllm-openai:cohere-asr-v2`)로 OpenAI 호환 `/v1/audio/transcriptions` 를 서빙합니다.
결과(접속 정보, API 키)는 config.json 에 저장됩니다.

기본값:
  model          = CohereLabs/cohere-transcribe-2.0-vllm  (Nano: CohereLabs/cohere-transcribe-2.0-nano)
  instance_type  = g6.xlarge
  region         = --region > config > AWS 기본 리전 > ap-northeast-2
  allowed_cidr   = 설치 머신 공인 IP /32 (감지 실패 시 설치 중단; 0.0.0.0/0 은 명시해야 허용)
  api_key        = 자동 생성 (config.json 에 저장, test_asr.py 가 사용)

실행:
  python installer.py
  python installer.py --region us-east-1
  python installer.py --instance-type g5.xlarge
  python installer.py --allowed-cidr 203.0.113.10/32
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "config.json"
CDK_DIR = SCRIPT_DIR / "deploy" / "ec2"

STACK_NAME = "cohere-transcribe-ec2"  # deploy/ec2/lib/cohere-asr-stack.ts 의 STACK_NAME 과 동일
DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0-vllm"
DEFAULT_INSTANCE_TYPE = "g6.xlarge"
DEFAULT_REGION = "ap-northeast-2"
DEFAULT_IMAGE = "vllm/vllm-openai:cohere-asr-v2"
DEFAULT_PORT = 8000
DEFAULT_VOLUME_GB = 100
# 실제 오류 예: "We currently do not have sufficient g6.xlarge capacity in the Availability Zone ..."
CAPACITY_MARKERS = (
    "insufficientinstancecapacity",
    "insufficient capacity",
    "do not have sufficient",
    "capacity in the availability zone",
    "unsupported",
    "not supported in your requested availability zone",
    "no spot capacity",
    "spot capacity",
    "maxspotinstancecountexceeded",
    "spotmaxpricetoolow",
)
READY_TIMEOUT_S = 1800
READY_POLL_S = 15


def log(msg: str) -> None:
    print(msg, flush=True)


def load_config() -> dict[str, Any]:
    if CONFIG_PATH.is_file():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError as exc:
            log(f"config.json 파싱 실패, 새로 작성합니다: {exc}")
    return {}


def save_config(config: dict[str, Any]) -> None:
    # API 키가 들어 있으므로 소유자만 읽도록 한다.
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(CONFIG_PATH, 0o600)


def detect_public_cidr() -> str | None:
    try:
        with urllib.request.urlopen("https://checkip.amazonaws.com", timeout=5) as resp:
            ip = resp.read().decode("utf-8").strip()
        if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", ip):
            return f"{ip}/32"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        log(f"공인 IP 감지 실패: {exc}")
    return None


def build_config(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    region = args.region or config.get("region") or boto3.Session().region_name or DEFAULT_REGION
    account_id = boto3.Session(region_name=region).client("sts").get_caller_identity()["Account"]

    ec2 = config.get("ec2") if isinstance(config.get("ec2"), dict) else {}

    allowed_cidr = args.allowed_cidr or ec2.get("allowed_cidr") or detect_public_cidr()
    if not allowed_cidr:
        raise RuntimeError(
            "공인 IP 를 감지하지 못했습니다. --allowed-cidr x.x.x.x/32 로 지정하세요 "
            "(전체 공개는 --allowed-cidr 0.0.0.0/0 을 직접 지정해야 합니다)."
        )
    if allowed_cidr == "0.0.0.0/0":
        log("경고: allowed_cidr=0.0.0.0/0 — 전 세계에 포트가 열립니다. API 키로만 보호됩니다.")

    api_key = args.api_key or ec2.get("api_key") or secrets.token_urlsafe(32)

    config.update(
        {
            "project": "cohere-transcribe",
            "account_id": account_id,
            "region": region,
            "model": {
                "hub_id": args.model or (config.get("model") or {}).get("hub_id") or DEFAULT_MODEL,
                "served_name": "cohere",
            },
        }
    )
    config["ec2"] = {
        **ec2,
        "stack_name": STACK_NAME,
        "instance_type": args.instance_type or ec2.get("instance_type") or DEFAULT_INSTANCE_TYPE,
        "port": args.port or ec2.get("port") or DEFAULT_PORT,
        "vllm_image": args.vllm_image or ec2.get("vllm_image") or DEFAULT_IMAGE,
        "volume_size_gb": args.volume_size_gb or ec2.get("volume_size_gb") or DEFAULT_VOLUME_GB,
        "allowed_cidr": allowed_cidr,
        "api_key": api_key,
        "hf_token": args.hf_token or os.environ.get("HF_TOKEN") or ec2.get("hf_token") or "",
        "max_num_seqs": args.max_num_seqs or ec2.get("max_num_seqs") or 64,
        "availability_zone": args.availability_zone or "",
        "spot": args.spot if args.spot is not None else bool(ec2.get("spot", False)),
        "spot_max_price": args.spot_max_price or ec2.get("spot_max_price") or "",
    }
    config["notes"] = {
        "destroy": "python uninstaller.py --yes",
        "test": "python test_asr.py --audio sample.wav --language ko",
    }
    return config


def run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    log(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def ensure_node_deps() -> None:
    if not shutil.which("npx") or not shutil.which("npm"):
        raise RuntimeError("Node.js 22+ (npm/npx) 가 필요합니다.")
    if not (CDK_DIR / "node_modules").is_dir():
        run(["npm", "install"], cwd=CDK_DIR)


def ensure_cdk_bootstrap(account_id: str, region: str) -> None:
    cfn = boto3.client("cloudformation", region_name=region)
    try:
        status = cfn.describe_stacks(StackName="CDKToolkit")["Stacks"][0]["StackStatus"]
        if status.endswith("_COMPLETE"):
            log(f"CDK bootstrap 확인: CDKToolkit ({status})")
            return
    except ClientError:
        pass
    log("CDK bootstrap 실행...")
    env = {**os.environ, "AWS_DEFAULT_REGION": region}
    run(["npx", "cdk", "bootstrap", f"aws://{account_id}/{region}"], cwd=CDK_DIR, env=env)


def az_candidates(region: str, preferred: str) -> list[str]:
    """인스턴스 타입을 실제로 제공하는 AZ 만 추려 선호 AZ 를 앞에 둔다."""
    ec2 = boto3.client("ec2", region_name=region)
    return az_candidates_from(ec2, region, preferred)


def az_candidates_from(ec2: Any, region: str, preferred: str) -> list[str]:
    azs = [
        az["ZoneName"]
        for az in ec2.describe_availability_zones(
            Filters=[{"Name": "state", "Values": ["available"]}]
        )["AvailabilityZones"]
        if az["ZoneName"].startswith(region)
    ]
    if preferred and preferred in azs:
        azs = [preferred] + [a for a in azs if a != preferred]
    return azs


def azs_offering(region: str, instance_type: str) -> set[str]:
    ec2 = boto3.client("ec2", region_name=region)
    resp = ec2.describe_instance_type_offerings(
        LocationType="availability-zone",
        Filters=[{"Name": "instance-type", "Values": [instance_type]}],
    )
    return {o["Location"] for o in resp["InstanceTypeOfferings"]}


def find_default_public_subnet(region: str, az: str) -> str:
    ec2 = boto3.client("ec2", region_name=region)
    vpcs = ec2.describe_vpcs(Filters=[{"Name": "isDefault", "Values": ["true"]}])["Vpcs"]
    if not vpcs:
        raise RuntimeError(f"{region}: default VPC 가 없습니다")
    subnets = ec2.describe_subnets(
        Filters=[
            {"Name": "vpc-id", "Values": [vpcs[0]["VpcId"]]},
            {"Name": "availability-zone", "Values": [az]},
        ]
    )["Subnets"]
    if not subnets:
        raise RuntimeError(f"{region}/{az}: default VPC 서브넷이 없습니다")
    public = [s for s in subnets if s.get("MapPublicIpOnLaunch")]
    return (public or subnets)[0]["SubnetId"]


def delete_stack_if_exists(region: str, stack_name: str) -> None:
    cfn = boto3.client("cloudformation", region_name=region)
    try:
        status = cfn.describe_stacks(StackName=stack_name)["Stacks"][0]["StackStatus"]
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {"ValidationError", "ResourceNotFoundException"}:
            return
        raise
    # 정상 배포된 스택(CREATE/UPDATE_COMPLETE)은 건드리지 않고 업데이트하게 둔다.
    if status in {"CREATE_COMPLETE", "UPDATE_COMPLETE"}:
        return
    if status == "DELETE_COMPLETE":
        return
    log(f"실패/중간 상태 스택 삭제: {stack_name} ({status})")
    cfn.delete_stack(StackName=stack_name)
    cfn.get_waiter("stack_delete_complete").wait(
        StackName=stack_name, WaiterConfig={"Delay": 15, "MaxAttempts": 80}
    )


def cdk_context_args(config: dict[str, Any]) -> list[str]:
    e = config["ec2"]
    pairs = {
        "model": config["model"]["hub_id"],
        "instance_type": e["instance_type"],
        "spot": str(bool(e.get("spot"))).lower(),
        "spot_max_price": e.get("spot_max_price") or "",
        "availability_zone": e.get("availability_zone") or "",
        "subnet_id": e.get("subnet_id") or "",
        "volume_size_gb": e["volume_size_gb"],
        "port": e["port"],
        "allowed_cidr": e["allowed_cidr"],
        "max_num_seqs": e["max_num_seqs"],
        "vllm_image": e["vllm_image"],
        "api_key": e.get("api_key") or "",
        "hf_token": e.get("hf_token") or "",
    }
    args: list[str] = []
    for key, value in pairs.items():
        args += ["-c", f"{key}={value}"]
    return args


def deploy_with_az_fallback(config: dict[str, Any], *, lock_az: bool) -> None:
    region = config["region"]
    e = config["ec2"]
    offered = azs_offering(region, e["instance_type"])
    if not offered:
        raise RuntimeError(
            f"{region} 에서 {e['instance_type']} 를 제공하는 AZ 가 없습니다. "
            "--region 또는 --instance-type 을 바꾸세요."
        )
    preferred = e.get("availability_zone") or ""
    candidates = [a for a in az_candidates(region, preferred) if a in offered]
    if lock_az and preferred:
        candidates = [a for a in candidates if a == preferred]
    if not candidates:
        raise RuntimeError(f"사용 가능한 AZ 가 없습니다 (제공 AZ: {sorted(offered)})")

    env = {
        **os.environ,
        "AWS_DEFAULT_REGION": region,
        "CDK_DEFAULT_REGION": region,
        "CDK_DEFAULT_ACCOUNT": str(config["account_id"]),
    }
    last_err: BaseException | None = None
    for idx, az in enumerate(candidates, 1):
        try:
            subnet_id = find_default_public_subnet(region, az)
        except RuntimeError as exc:
            log(f"AZ {az} 건너뜀: {exc}")
            continue
        e["availability_zone"] = az
        e["subnet_id"] = subnet_id
        save_config(config)
        log(f"AZ 시도 [{idx}/{len(candidates)}]: {az} (subnet={subnet_id})")
        delete_stack_if_exists(region, STACK_NAME)
        cmd = [
            "npx", "cdk", "deploy", *cdk_context_args(config),
            "--require-approval", "never", "--progress", "events",
        ]
        try:
            run(cmd, cwd=CDK_DIR, env=env)
            return
        except subprocess.CalledProcessError as exc:
            last_err = exc
            reason = _create_failed_reason(region)
            text = f"{exc} {reason}".lower()
            if lock_az or not any(m in text for m in CAPACITY_MARKERS):
                raise
            log(f"AZ {az} 용량/미지원 — 다음 AZ 시도. reason={reason[:200]}")
    if last_err:
        raise last_err
    raise RuntimeError("배포할 AZ 가 없습니다")


def _create_failed_reason(region: str) -> str:
    try:
        events = boto3.client("cloudformation", region_name=region).describe_stack_events(
            StackName=STACK_NAME
        ).get("StackEvents", [])
        # 롤백 중 다른 리소스의 "취소됨" 이벤트가 섞이므로 용량 오류를 우선 찾는다.
        reasons = [
            ev.get("ResourceStatusReason") or ""
            for ev in events
            if ev.get("ResourceStatus") == "CREATE_FAILED"
        ]
        for r in reasons:
            if any(m in r.lower() for m in CAPACITY_MARKERS):
                return r
        return reasons[0] if reasons else ""
    except ClientError:
        pass
    return ""


def refresh_config_from_aws(config: dict[str, Any]) -> None:
    cfn = boto3.client("cloudformation", region_name=config["region"])
    stack = cfn.describe_stacks(StackName=STACK_NAME)["Stacks"][0]
    out = {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}
    config["ec2"].update(
        {
            "stack_arn": stack["StackId"],
            "instance_id": out.get("InstanceId"),
            "public_ip": out.get("PublicIp"),
            "private_ip": out.get("PrivateIp"),
            "spot": out.get("Spot") == "true",
            "availability_zone": out.get("AvailabilityZone") or config["ec2"].get("availability_zone"),
            "security_group_id": out.get("SecurityGroupId"),
            "base_url": out.get("BaseUrl"),
            "transcriptions_url": out.get("TranscriptionsUrl"),
            "status": "bootstrapping",
            "deployed_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        }
    )


def wait_for_vllm(config: dict[str, Any], *, timeout_s: int) -> None:
    e = config["ec2"]
    url = f"{e['base_url'].rstrip('/')}/models"
    log(f"vLLM 준비 대기: {url} (timeout={timeout_s}s; 첫 기동은 이미지/모델 다운로드로 5~15분)")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {e['api_key']}"})
    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if 200 <= resp.status < 300:
                    log(f"vLLM ready: {resp.read().decode('utf-8', 'replace')[:200]}")
                    e["status"] = "InService"
                    return
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}"
            if exc.code in (401, 403):
                raise RuntimeError("API 키가 거부되었습니다 (config.json ec2.api_key 확인).") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_err = str(exc)
        log(f"  … waiting ({last_err or 'not ready'})")
        time.sleep(READY_POLL_S)
    e["status"] = "TimedOut"
    raise TimeoutError(
        f"{timeout_s}s 내에 준비되지 않았습니다. SSM 으로 접속해 `docker logs cohere-asr`, "
        f"`/var/log/cohere-asr-bootstrap.log` 를 확인하세요. last_err={last_err}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cohere Transcribe 2 EC2 (vLLM) 설치")
    p.add_argument("--region", help=f"AWS 리전 (기본: config > 세션 > {DEFAULT_REGION})")
    p.add_argument("--model", help=f"HF 모델 id (기본: {DEFAULT_MODEL})")
    p.add_argument("--instance-type", help=f"EC2 타입 (기본: {DEFAULT_INSTANCE_TYPE})")
    p.add_argument("--allowed-cidr", help="API 포트 허용 CIDR (기본: 이 머신 공인 IP/32)")
    p.add_argument("--availability-zone", help="선호 AZ (용량 부족 시 다른 AZ 로 재시도)")
    p.add_argument("--spot", action=argparse.BooleanOptionalAction, default=None,
                   help="Spot 인스턴스 사용 (기본: config 값, 없으면 off). 중단되면 인스턴스가 사라집니다")
    p.add_argument("--spot-max-price", help="Spot 상한 $/hr (생략 시 On-Demand 가격까지)")
    p.add_argument("--lock-az", action="store_true", help="지정 AZ 만 사용")
    p.add_argument("--port", type=int, help=f"API 포트 (기본: {DEFAULT_PORT})")
    p.add_argument("--volume-size-gb", type=int, help=f"루트 EBS GiB (기본: {DEFAULT_VOLUME_GB})")
    p.add_argument("--vllm-image", help=f"Docker 이미지 (기본: {DEFAULT_IMAGE})")
    p.add_argument("--max-num-seqs", type=int, help="vLLM 최대 동시 시퀀스 (기본: 64)")
    p.add_argument("--api-key", help="API 키 (기본: 자동 생성)")
    p.add_argument("--hf-token", help="Hugging Face 토큰 (또는 HF_TOKEN env; 공개 모델이면 불필요)")
    p.add_argument("--skip-wait", action="store_true", help="vLLM ready 대기 생략")
    p.add_argument("--ready-timeout", type=int, default=READY_TIMEOUT_S, help="ready 대기 초")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(SCRIPT_DIR)
    log("=" * 60)
    log("cohere-transcribe — EC2 설치 (vLLM / Cohere Transcribe 2)")
    log("=" * 60)
    try:
        config = build_config(load_config(), args)
        save_config(config)
        e = config["ec2"]
        log(f"account     : {config['account_id']}")
        log(f"region      : {config['region']}")
        log(f"model       : {config['model']['hub_id']}")
        log(f"instance    : {e['instance_type']} ({'spot' if e.get('spot') else 'on-demand'})")
        log(f"allowed_cidr: {e['allowed_cidr']}")
        log("주의: EC2 는 기동 중 시간당 과금됩니다. 테스트 후 `python uninstaller.py --yes` 로 삭제하세요.")

        ensure_node_deps()
        ensure_cdk_bootstrap(str(config["account_id"]), config["region"])
        deploy_with_az_fallback(config, lock_az=bool(args.lock_az))
        refresh_config_from_aws(config)
        save_config(config)

        if not args.skip_wait:
            try:
                wait_for_vllm(config, timeout_s=args.ready_timeout)
            finally:
                save_config(config)
    except NoCredentialsError:
        log("Error: AWS 자격 증명을 찾을 수 없습니다.")
        return 1
    except subprocess.CalledProcessError as exc:
        log(f"Error: 명령 실패 (exit {exc.returncode})")
        return exc.returncode or 1
    except (ClientError, OSError, ValueError, RuntimeError, TimeoutError) as exc:
        log(f"Error: {exc}")
        return 1

    e = config["ec2"]
    log("\n" + "=" * 60)
    log("설치 완료")
    log("=" * 60)
    log(f"instance : {e.get('instance_id')} ({e.get('instance_type')}, {e.get('availability_zone')})")
    log(f"status   : {e.get('status')}")
    log(f"base_url : {e.get('base_url')}")
    log(f"config   : {CONFIG_PATH}  (API 키 포함 — 커밋 금지)")
    log("테스트    : python test_asr.py --audio sample.wav --language ko")
    log("삭제      : python uninstaller.py --yes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
