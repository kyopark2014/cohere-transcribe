#!/usr/bin/env node
import { App } from "aws-cdk-lib";
import { CohereAsrEc2Stack, STACK_NAME } from "../lib/cohere-asr-stack";

const app = new App();

new CohereAsrEc2Stack(app, STACK_NAME, {
  env: {
    account: process.env.CDK_DEFAULT_ACCOUNT,
    region: process.env.CDK_DEFAULT_REGION,
  },
});
