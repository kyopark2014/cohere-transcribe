import * as fs from "fs";
import * as path from "path";
import { Aspects, CfnOutput, RemovalPolicy, Stack, StackProps, Tags } from "aws-cdk-lib";
import * as ec2 from "aws-cdk-lib/aws-ec2";
import * as iam from "aws-cdk-lib/aws-iam";
import { Construct, IConstruct } from "constructs";

/** installer.py / uninstaller.py 와 동일한 고정 스택 이름. */
export const STACK_NAME = "cohere-transcribe-ec2";

const DLAMI_SSM =
  "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id";

function assertGpuInstanceType(instanceType: string): void {
  const family = instanceType.split(".")[0];
  if (!/^(g|p)\d/.test(family)) {
    throw new Error(`${instanceType}: GPU 인스턴스(g*/p*)가 필요합니다`);
  }
}

/** env 파일에 한 줄로 들어가므로 개행을 제거한다. */
function oneLine(value: string): string {
  return value.replace(/[\r\n]+/g, " ").trim();
}

/**
 * Cohere Transcribe 2 를 vLLM(OpenAI 호환 /v1/audio/transcriptions)으로 서빙하는 단일 EC2.
 * 모델 가중치는 컨테이너 시작 시 Hugging Face Hub 에서 받는다.
 */
export class CohereAsrEc2Stack extends Stack {
  constructor(scope: Construct, id: string, props?: StackProps) {
    super(scope, id, props);

    const ctx = (key: string) => this.node.tryGetContext(key);
    const modelId = String(ctx("model"));
    const instanceType = String(ctx("instance_type") || "g6.xlarge").trim();
    assertGpuInstanceType(instanceType);

    const port = Number(ctx("port") || 8000);
    const volumeSize = Number(ctx("volume_size_gb") || 100);
    const allowedCidr = String(ctx("allowed_cidr") || "0.0.0.0/0");
    const vllmImage = String(ctx("vllm_image") || "vllm/vllm-openai:cohere-asr-v2");
    const availabilityZone = String(ctx("availability_zone") || "").trim();
    const subnetId = String(ctx("subnet_id") || "").trim();
    const useSpot = ["true", "1"].includes(String(ctx("spot") || "false").toLowerCase());
    const spotMaxPrice = String(ctx("spot_max_price") || "").trim();

    if (availabilityZone && !availabilityZone.startsWith(this.region)) {
      throw new Error(
        `availability_zone=${availabilityZone} 이(가) 스택 리전 ${this.region} 과 맞지 않습니다`,
      );
    }

    const vpc = ec2.Vpc.fromLookup(this, "Vpc", { isDefault: true });

    const sg = new ec2.SecurityGroup(this, "SecurityGroup", {
      vpc,
      description: `cohere-transcribe vLLM API (:${port})`,
      allowAllOutbound: true,
    });
    sg.addIngressRule(
      ec2.Peer.ipv4(allowedCidr),
      ec2.Port.tcp(port),
      `vLLM ASR API from ${allowedCidr}`,
    );

    const role = new iam.Role(this, "InstanceRole", {
      assumedBy: new iam.ServicePrincipal("ec2.amazonaws.com"),
      managedPolicies: [
        iam.ManagedPolicy.fromAwsManagedPolicyName("AmazonSSMManagedInstanceCore"),
        iam.ManagedPolicy.fromAwsManagedPolicyName("CloudWatchAgentServerPolicy"),
      ],
    });

    const machineImage = ec2.MachineImage.fromSsmParameter(DLAMI_SSM, {
      os: ec2.OperatingSystemType.LINUX,
    });

    // 설정은 env 파일, 로직은 bootstrap.sh 로 분리해 쉘 인젝션을 피한다.
    const envBody = [
      `MODEL_ID=${oneLine(modelId)}`,
      `VLLM_IMAGE=${oneLine(vllmImage)}`,
      `PORT=${port}`,
      `MAX_NUM_SEQS=${Number(ctx("max_num_seqs") || 64)}`,
      `MAX_NUM_BATCHED_TOKENS=${Number(ctx("max_num_batched_tokens") || 16384)}`,
      `GPU_MEMORY_UTILIZATION=${oneLine(String(ctx("gpu_memory_utilization") || "0.9"))}`,
      `SERVE_ARGS=${oneLine(String(ctx("serve_args") || ""))}`,
      `VLLM_API_KEY=${oneLine(String(ctx("api_key") || ""))}`,
      `HF_TOKEN=${oneLine(String(ctx("hf_token") || ""))}`,
    ].join("\n");
    const bootstrap = fs.readFileSync(
      path.join(__dirname, "..", "scripts", "bootstrap.sh"),
      "utf8",
    );

    // 주의: -x 를 쓰지 않는다 (API 키/토큰이 cloud-init 로그에 남지 않도록).
    const userData = ec2.UserData.forLinux();
    userData.addCommands(
      "set -eu",
      "umask 077",
      `cat >/etc/cohere-asr.env <<'COHERE_ENV_EOF'\n${envBody}\nCOHERE_ENV_EOF`,
      "umask 022",
      `cat >/opt/cohere-asr-bootstrap.sh <<'COHERE_BOOT_EOF'\n${bootstrap}\nCOHERE_BOOT_EOF`,
      "chmod +x /opt/cohere-asr-bootstrap.sh",
      "nohup /opt/cohere-asr-bootstrap.sh >/var/log/cohere-asr-bootstrap.nohup.log 2>&1 &",
    );

    // installer.py 가 default VPC 의 서브넷 id 를 직접 넘긴다 (lookup 기반 선택은 불안정).
    let vpcSubnets: ec2.SubnetSelection;
    if (subnetId) {
      if (!availabilityZone) {
        throw new Error("subnet_id 를 쓰려면 availability_zone 도 필요합니다");
      }
      vpcSubnets = {
        subnets: [
          ec2.Subnet.fromSubnetAttributes(this, "SelectedSubnet", { subnetId, availabilityZone }),
        ],
      };
    } else {
      vpcSubnets = availabilityZone
        ? { subnetType: ec2.SubnetType.PUBLIC, availabilityZones: [availabilityZone] }
        : { subnetType: ec2.SubnetType.PUBLIC };
    }

    const instance = new ec2.Instance(this, "Instance", {
      vpc,
      vpcSubnets,
      instanceType: new ec2.InstanceType(instanceType),
      machineImage,
      securityGroup: sg,
      role,
      userData,
      blockDevices: [
        {
          deviceName: "/dev/xvda",
          volume: ec2.BlockDeviceVolume.ebs(volumeSize, {
            volumeType: ec2.EbsDeviceVolumeType.GP3,
            encrypted: true,
            deleteOnTermination: true,
          }),
        },
      ],
      requireImdsv2: true,
      detailedMonitoring: false,
    });

    // Spot: CDK Instance 는 Spot 옵션을 받지 않는다. requireImdsv2 가 synth 시점에 만드는
    // Launch Template 에 넣어야 하므로, 템플릿이 생긴 뒤 방문하는 Aspect 로 override 한다.
    // one-time + terminate: 중단되면 인스턴스가 사라지므로 재설치가 필요하다 (테스트 용도).
    if (useSpot) {
      Aspects.of(this).add({
        visit: (node: IConstruct) => {
          if (node instanceof ec2.CfnLaunchTemplate) {
            node.addPropertyOverride("LaunchTemplateData.InstanceMarketOptions", {
              MarketType: "spot",
              SpotOptions: {
                SpotInstanceType: "one-time",
                InstanceInterruptionBehavior: "terminate",
                ...(spotMaxPrice ? { MaxPrice: spotMaxPrice } : {}),
              },
            });
          }
        },
      });
    }

    instance.instance.applyRemovalPolicy(RemovalPolicy.DESTROY);
    Tags.of(instance).add("Name", STACK_NAME);
    Tags.of(instance).add("Spot", useSpot ? "true" : "false");
    Tags.of(instance).add("Project", "cohere-transcribe");

    new CfnOutput(this, "InstanceId", { value: instance.instanceId });
    new CfnOutput(this, "PublicIp", { value: instance.instancePublicIp });
    new CfnOutput(this, "PrivateIp", { value: instance.instancePrivateIp });
    new CfnOutput(this, "InstanceType", { value: instanceType });
    new CfnOutput(this, "AvailabilityZone", {
      value: availabilityZone || instance.instanceAvailabilityZone,
    });
    new CfnOutput(this, "Spot", { value: useSpot ? "true" : "false" });
    new CfnOutput(this, "Port", { value: String(port) });
    new CfnOutput(this, "BaseUrl", {
      value: `http://${instance.instancePublicIp}:${port}/v1`,
    });
    new CfnOutput(this, "TranscriptionsUrl", {
      value: `http://${instance.instancePublicIp}:${port}/v1/audio/transcriptions`,
    });
    new CfnOutput(this, "ModelSource", { value: `hf://${modelId}` });
    new CfnOutput(this, "VllmImage", { value: vllmImage });
    new CfnOutput(this, "SecurityGroupId", { value: sg.securityGroupId });
    new CfnOutput(this, "AllowedCidr", { value: allowedCidr });
  }
}
