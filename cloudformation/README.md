# CloudFormation

`genai-pgvector-labs.yml` is the workshop's root template. Workshop Studio deploys it for event
participants. Deploy it yourself to run the labs in your own AWS account.

## What the stack creates

- A VPC with three public and three private subnets.
- An Aurora PostgreSQL cluster with the RDS Data API turned on. The same nested stack creates the
  database secret, the secret of the read-only `mcp_reader` login for Lab 4, and the service role
  for the Lab 2 Knowledge Base.
- A Code Editor instance in the VPC. It clones this repository under `/workshop` and prepares the
  Python environment and the database settings.
- Three S3 buckets. `knowledgebase-<account-id>` holds the document for the Lab 2 Knowledge Base,
  `pgvector-lake-<account-id>` holds the Lab 4 order history, and
  `knowledgebase-<account-id>-access-logs` receives the access logs of the other two.

The three nested templates and the setup script load from the public workshop assets bucket that
`AssetsBucketName` and `AssetsBucketPrefix` name.

## Supported Regions

Deploy in US West (Oregon) `us-west-2` or US East (N. Virginia) `us-east-1`. The template's
`PinnedRegion` rule stops the stack in any other Region before it creates anything. Use the same
Region for the stack and every lab: the labs call Amazon Bedrock in that Region.

## Deploy

At an AWS event, use the provided stack. In your own account, deploy **one copy** across
both supported Regions. The template creates IAM roles with fixed, account-wide names.
Follow the [self-paced guide](https://catalog.workshops.aws/pgvector/en-US/1-introduction/c-prerequisites/selfpaced)
to check model subscriptions, permissions and costs before you begin.

CloudFormation reads a template from a file you upload or from Amazon S3, not from a GitHub
address. Clone this repository, or download `genai-pgvector-labs.yml` from this folder.

In the CloudFormation console, choose **Create stack**, then **With new resources (standard)**.
Under **Specify template**, choose **Upload a template file** and choose
`cloudformation/genai-pgvector-labs.yml`. On the review page, select every acknowledgement it
shows. The stack creates IAM roles with custom names, so the review page asks you to
acknowledge that.

With the AWS CLI, run these commands from the repository root. Set the Region and replace
`ACCOUNT_ID` and `YOUR_ROLE` with your account number and an existing IAM role name.

```bash
export AWS_REGION=us-west-2   # or us-east-1
aws cloudformation create-stack \
  --region "$AWS_REGION" \
  --stack-name genai-pgvector-workshop \
  --template-body file://cloudformation/genai-pgvector-labs.yml \
  --capabilities CAPABILITY_NAMED_IAM \
  --parameters \
    ParameterKey=ParticipantRoleArn,ParameterValue=arn:aws:iam::ACCOUNT_ID:role/YOUR_ROLE
```

Wait for `CREATE_COMPLETE` (up to 35 minutes), then open the private `CodeEditorURL`
output. The stack waits for Code Editor setup to end. If you open the editor early and its terminal
says setup is still running, check `cat ~/.workshop/setup-finished` there. Once it prints `ok`, run `exec bash`
and reload the tab. For `failed`, see [Code Editor troubleshooting](https://catalog.workshops.aws/pgvector/en-US/8-troubleshooting/1-code-editor-application-access).

## Parameters

| Parameter | Value |
| --- | --- |
| `ParticipantRoleArn` | Required, because it has no default. Workshop Studio fills it in. This template passes the value to no resource, so the ARN of any IAM role in your account works, such as your console role. |
| `AssetsBucketName`, `AssetsBucketPrefix` | Keep the defaults. They name the public bucket and prefix that hold the nested templates and the setup script. Keep the prefix's trailing slash. |
| `CodeEditorInstanceType` | `t4g.medium` by default, enough for every lab. |
| `CodeEditorVolumeSize` | 40 GB by default. |
| `FailStackOnSetupProblem` | Keep `false`. The stack then completes when setup ends with a problem, so you can fix it from the Code Editor terminal. Workshop Studio events use `true`. |
| `TemplateName`, `VpcName`, `VpcCIDR`, the six subnet CIDRs, `DefaultCodeRepository` | Keep the defaults. They are the values Workshop Studio uses. |

## Outputs

| Output | What it is |
| --- | --- |
| `CodeEditorURL` | The Code Editor URL, with your sign-in token. Open it in a browser. |
| `KnowledgeBaseRoleArn` | The ARN of the service role for the Lab 2 Knowledge Base, `AmazonBedrockExecutionRoleForKnowledgeBase_pgvector`. |
| `McpReaderSecretArn` | The ARN of the Secrets Manager secret that holds the read-only `mcp_reader` login for Lab 4. Lab 4 reads it as `MCP_READER_SECRET_ARN`. |
| `LakeBucket` | The S3 bucket for the Lab 4 order history (Parquet files). Lab 4 reads it as `LAKE_BUCKET`. |

The stack has no other outputs. In Code Editor, the workshop's setup script writes the two Lab 4
values to `~/.workshop/pg-env.sh`, so you do not copy them by hand.

## Cost and cleanup

The stack bills while it exists. The Aurora cluster runs Aurora Serverless v2 with a minimum of
8 ACUs, so it bills compute even when idle. The Code Editor instance bills while it runs. The
buckets hold little data.

For a self-paced stack, follow the [workshop cleanup guide](https://catalog.workshops.aws/pgvector/en-US/9-lab-cleanup).
Confirm the stack, account and Region. Remove the Lab 2 data source and Knowledge Base,
then the Lab 5 cache and its dedicated security group, if you created them. Empty the stack's
three buckets and record the four workshop log groups **before** you delete the stack.
Delete only the recorded groups after the stack is gone. Event organizers handle cleanup
for event accounts.

## Keeping the copy in step

`genai-pgvector-labs.yml` is a byte-identical copy of `static/genai-pgvector-labs.yml` in the workshop content
repository, which is not public. `genai-pgvector-labs.source.json` records the commit it was
copied from and its sha256. `tests/test_cloudformation.py` fails when the file changes and the
record does not. To update, copy the file byte for byte from the content repository, then record
the new commit and sha256.
