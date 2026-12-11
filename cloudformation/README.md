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

CloudFormation reads a template from a file you upload or from Amazon S3, not from a GitHub
address. Clone this repository, or download `genai-pgvector-labs.yml` from this folder.

In the CloudFormation console, choose **Create stack**, then **With new resources (standard)**.
Under **Specify template**, choose **Upload a template file** and choose
`cloudformation/genai-pgvector-labs.yml`. On the review page, select every acknowledgement it
shows. The stack creates IAM roles with custom names, so the review page asks you to
acknowledge that.

With the AWS CLI, run these commands from the repository root. Set the Region first:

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

The workshop's Self-Paced Setup page estimates 25 to 40 minutes. Wait for `CREATE_COMPLETE`.

## Parameters

| Parameter | Value |
| --- | --- |
| `ParticipantRoleArn` | Required, because it has no default. Workshop Studio fills it in. This template passes the value to no resource, so the ARN of any IAM role in your account works, such as your console role. |
| `AssetsBucketName`, `AssetsBucketPrefix` | Keep the defaults. They name the public bucket and prefix that hold the nested templates and the setup script. Keep the prefix's trailing slash. |
| `CodeEditorInstanceType` | `t4g.medium` by default, enough for every lab. |
| `CodeEditorVolumeSize` | 40 GB by default. |
| `TemplateName`, `VpcName`, `VpcCIDR`, the six subnet CIDRs, `DefaultCodeRepository` | Keep the defaults. They are the values Workshop Studio uses. |

## Outputs

| Output | What it is |
| --- | --- |
| `CodeEditorURL` | The Code Editor URL, with your sign-in token. Open it in a browser. |
| `CodeEditorUsername` | The user name for Code Editor, `participant`. |
| `CodeEditorPassword` | The password for Code Editor. |
| `APGClusterEndpoint` | The Aurora PostgreSQL cluster endpoint. |
| `DatabaseSecretName` | The name of the Secrets Manager secret that holds the database credentials, `apgpg-pgvector-secret`. |
| `McpReaderSecretArn` | The ARN of the Secrets Manager secret that holds the read-only `mcp_reader` login for Lab 4. Lab 4 reads it as `MCP_READER_SECRET_ARN`. |
| `KnowledgeBaseBucket` | The S3 bucket that holds the documents for the Lab 2 Knowledge Base. You upload the PostgreSQL 16 release notes to it in Lab 2. |
| `KnowledgeBaseRoleArn` | The service role for the Lab 2 Knowledge Base. |
| `LakeBucket` | The S3 bucket for the Lab 4 order history (Parquet files). Lab 4 reads it as `LAKE_BUCKET`. |
| `Region` | The AWS Region of the workshop resources. |
| `AccountID` | The AWS account ID. |

In Code Editor, the workshop's setup script writes these values to `~/.workshop/pg-env.sh`, so you
do not copy them by hand.

## Cost and cleanup

The stack bills while it exists. The Aurora cluster runs Aurora Serverless v2 with a minimum of
8 ACUs, so it bills compute even when idle. The Code Editor instance bills while it runs. The
buckets hold little data.

Delete in this order. The workshop's Cleanup page has the commands.

1. The Knowledge Base `aurora-pg-demo-kb` from Lab 2, which you created in the console.
2. The ElastiCache cache `azflights-cache` from Lab 5, then its security group `azflights-cache-sg`.
3. The objects in the three buckets. CloudFormation cannot delete a bucket that holds objects.
4. The stack.

## Keeping the copy in step

This file is a byte-identical copy of `static/genai-pgvector-labs.yml` in the workshop content
repository, which is not public. `genai-pgvector-labs.source.json` records the commit it was
copied from and its sha256. `tests/test_cloudformation.py` fails when the file changes and the
record does not. To update, copy the file byte for byte from the content repository, then record
the new commit and sha256.
