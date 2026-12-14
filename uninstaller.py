#!/usr/bin/env python3
"""Cohere Transcribe 2 EC2 삭제 스크립트.

CloudFormation 스택(EC2, 보안 그룹, IAM 역할)을 삭제하고 config.json 의 배포 필드를 정리합니다.
CDK 앱을 거치지 않고 스택을 직접 삭제하므로 Node.js 없이도 동작합니다.
(CDKToolkit 부트스트랩 스택은 다른 CDK 프로젝트와 공유되므로 삭제하지 않습니다.)

실행:
  python uninstaller.py
  python uninstaller.py --yes
  python uninstaller.py --region ap-northeast-2 --yes
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "config.json"
STACK_NAME = "cohere-transcribe-ec2"
DEFAULT_REGION = "ap-northeast-2"

# 배포마다 달라지는 값. 남겨 두면 다음 설치가 삭제된 배포의 설정을 재사용한다.
# (특히 api_key: 설치 스크립트는 config 의 키를 재사용하므로 삭제 시 폐기해야 한다.)
DEPLOYED_FIELDS = (
    "stack_arn", "instance_id", "public_ip", "private_ip", "security_group_id",
    "base_url", "transcriptions_url", "subnet_id", "availability_zone",
    "deployed_at", "api_key",
)


def log(msg: str) -> None:
    print(msg, flush=True)


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError as exc:
        log(f"config.json 파싱 실패: {exc}")
        return {}


def save_config(config: dict[str, Any]) -> None:
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(CONFIG_PATH, 0o600)


def stack_status(cfn: Any) -> str | None:
    try:
        status = cfn.describe_stacks(StackName=STACK_NAME)["Stacks"][0]["StackStatus"]
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {"ValidationError", "ResourceNotFoundException"}:
            return None
        raise
    return None if status == "DELETE_COMPLETE" else status


def confirm(prompt: str, *, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    try:
        return input(f"{prompt} [y/N]: ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def find_leftovers(region: str) -> list[str]:
    """삭제 후 남은 프로젝트 리소스를 찾는다 (Project=cohere-transcribe 태그 기준)."""
    ec2 = boto3.client("ec2", region_name=region)
    left: list[str] = []
    f = [{"Name": "tag:Project", "Values": ["cohere-transcribe"]}]
    for r in ec2.describe_instances(Filters=f)["Reservations"]:
        for i in r["Instances"]:
            if i["State"]["Name"] not in ("terminated", "shutting-down"):
                left.append(f"인스턴스 {i['InstanceId']} ({i['State']['Name']})")
    for v in ec2.describe_volumes(Filters=f)["Volumes"]:
        left.append(f"볼륨 {v['VolumeId']} ({v['State']})")
    for g in ec2.describe_security_groups()["SecurityGroups"]:
        if g["GroupName"].startswith(STACK_NAME):
            left.append(f"보안 그룹 {g['GroupId']}")
    for lt in ec2.describe_launch_templates()["LaunchTemplates"]:
        if lt["LaunchTemplateName"].startswith("Instance"):
            tags = {t["Key"]: t["Value"] for t in lt.get("Tags", [])}
            if tags.get("aws:cloudformation:stack-name") == STACK_NAME:
                left.append(f"Launch Template {lt['LaunchTemplateId']}")
    for iam_role in boto3.client("iam").list_roles()["Roles"]:
        if iam_role["RoleName"].startswith(STACK_NAME):
            left.append(f"IAM 역할 {iam_role['RoleName']}")
    return left


def wait_spot_requests_closed(region: str, timeout_s: int = 90) -> list[str]:
    """인스턴스 종료 후 Spot 요청이 closed 가 될 때까지 잠시 대기하고, 남은 요청 id 를 돌려준다."""
    ec2 = boto3.client("ec2", region_name=region)
    deadline = time.time() + timeout_s
    while True:
        open_reqs = [
            r["SpotInstanceRequestId"]
            for r in ec2.describe_spot_instance_requests()["SpotInstanceRequests"]
            if r["State"] in ("open", "active") and _is_ours(ec2, r.get("InstanceId"))
        ]
        if not open_reqs or time.time() >= deadline:
            return open_reqs
        time.sleep(5)


def _is_ours(ec2: Any, instance_id: str | None) -> bool:
    if not instance_id:
        return False
    try:
        tags = ec2.describe_instances(InstanceIds=[instance_id])["Reservations"][0]["Instances"][0].get("Tags", [])
    except (ClientError, IndexError):
        return False
    return {t["Key"]: t["Value"] for t in tags}.get("Project") == "cohere-transcribe"


def clear_deployed_fields(config: dict[str, Any]) -> None:
    ec2 = config.get("ec2")
    if isinstance(ec2, dict):
        for key in DEPLOYED_FIELDS:
            ec2.pop(key, None)
        ec2["status"] = "Deleted"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cohere Transcribe 2 EC2 삭제")
    p.add_argument("--region", help="AWS 리전 (기본: config > 세션 > ap-northeast-2)")
    p.add_argument("-y", "--yes", action="store_true", help="확인 없이 삭제")
    args = p.parse_args(argv)
    os.chdir(SCRIPT_DIR)

    log("=" * 60)
    log("cohere-transcribe — EC2 삭제")
    log("=" * 60)

    try:
        config = load_config()
        region = args.region or config.get("region") or boto3.Session().region_name or DEFAULT_REGION
        cfn = boto3.client("cloudformation", region_name=region)
        account_id = boto3.client("sts", region_name=region).get_caller_identity()["Account"]
        log(f"account : {account_id}")
        log(f"region  : {region}")
        log(f"stack   : {STACK_NAME}")

        status = stack_status(cfn)
        if status is None:
            log("스택이 없거나 이미 삭제되었습니다.")
        else:
            if not confirm(f"스택 '{STACK_NAME}' ({status}) 과 EC2 인스턴스를 삭제할까요?", assume_yes=args.yes):
                log("취소됨")
                return 1
            cfn.delete_stack(StackName=STACK_NAME)
            log("삭제 진행 중... (보통 1~3분)")
            cfn.get_waiter("stack_delete_complete").wait(
                StackName=STACK_NAME, WaiterConfig={"Delay": 10, "MaxAttempts": 90}
            )
            # 삭제 실패 시 waiter 가 예외를 던지므로 여기 도달하면 성공.

        # 삭제 확인: 스택이 사라졌는지, 남은 리소스가 없는지 직접 조회한다.
        if stack_status(cfn) is not None:
            raise RuntimeError(f"스택이 아직 남아 있습니다: {stack_status(cfn)}")
        open_spot = wait_spot_requests_closed(region)
        leftovers = find_leftovers(region) + [f"Spot 요청 {r} (열림)" for r in open_spot]
        if leftovers:
            log("경고: 남은 리소스가 있습니다 — 콘솔에서 확인해 직접 삭제하세요.")
            for item in leftovers:
                log(f"  - {item}")
        else:
            log("확인: 남은 인스턴스/볼륨/보안 그룹/Launch Template/IAM 역할/Spot 요청 없음")

        clear_deployed_fields(config)
        config["region"] = region
        config["account_id"] = account_id
        save_config(config)
    except NoCredentialsError:
        log("Error: AWS 자격 증명을 찾을 수 없습니다.")
        return 1
    except (ClientError, OSError) as exc:
        log(f"Error: {exc}")
        return 1
    except Exception as exc:  # boto3 WaiterError 등: 삭제 실패는 config 를 건드리지 않고 알린다.
        log(f"Error: 스택 삭제가 완료되지 않았습니다 — 콘솔에서 {STACK_NAME} 이벤트를 확인하세요. ({exc})")
        return 1

    log("\n" + "=" * 60)
    log("삭제 완료")
    log("=" * 60)
    log(f"config  : {CONFIG_PATH}")
    log("재설치   : python installer.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
