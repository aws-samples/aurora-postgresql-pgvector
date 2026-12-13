# Contributing Guidelines

For a correction to a [workshop guide](https://catalog.workshops.aws/pgvector/en-US) page,
email [pgvector-usecase@amazon.com](mailto:pgvector-usecase@amazon.com) with the lab, task
and step. For a problem with the notebook, scripts, apps or template, use the issue tracker
below. Report suspected security issues [privately](#security-issue-notifications).

## Reporting Bugs/Feature Requests

Search [open and closed issues](https://github.com/aws-samples/aurora-postgresql-pgvector/issues)
before filing a report. Include enough detail for someone else to reproduce it.

* Give the lab number, command or notebook section, what you expected and what happened.
* Include the revision from `git rev-parse --short HEAD`, the AWS Region and whether you
  used an event, your own stack or a local installation.
* Include the relevant output of `uv run python -m workshop_common.check 1`, replacing
  `1` with your lab number. Mention any edits that affect the result.

Remove account IDs, credentials, private data, Code Editor sign-in links and secret values
from logs and screenshots. Never attach `.env` or the contents of `~/.workshop/`.

## Contributing via Pull Requests
Contributions via pull requests are much appreciated. Before sending us a pull request, please ensure that:

1. You are working against the latest source on the *main* branch.
2. You check existing open, and recently merged, pull requests to make sure someone else hasn't addressed the problem already.
3. You open an issue to discuss any significant work - we would hate for your time to be wasted.

To send us a pull request, please:

1. Fork the repository.
2. Modify the source; please focus on the specific change you are contributing. If you also reformat all the code, it will be hard for us to focus on your change.
3. Run the [local checks](README.md#contributing) against disposable services. Include a
   regression test for a bug fix and report any tests you skipped.
4. Commit to your fork using clear commit messages.
5. Send us a pull request, answering any default questions in the pull request interface.
6. Pay attention to any automated CI failures reported in the pull request, and stay involved in the conversation.

GitHub provides instructions for [forking a repository](https://help.github.com/articles/fork-a-repo/) and
[creating a pull request](https://help.github.com/articles/creating-a-pull-request/).


## Finding contributions to work on
Looking at the existing issues is a great way to find something to contribute on. As our projects, by default, use the default GitHub issue labels (enhancement/bug/duplicate/help wanted/invalid/question/wontfix), looking at any 'help wanted' issues is a great place to start.


## Code of Conduct
This project has adopted the [Amazon Open Source Code of Conduct](https://aws.github.io/code-of-conduct).
For more information see the [Code of Conduct FAQ](https://aws.github.io/code-of-conduct-faq) or contact
opensource-codeofconduct@amazon.com with any additional questions or comments.


## Security issue notifications
If you discover a potential security issue in this project we ask that you notify AWS/Amazon Security via our [vulnerability reporting page](https://aws.amazon.com/security/vulnerability-reporting/). Please do **not** create a public github issue.


## Licensing

See the [LICENSE](LICENSE) file for our project's licensing. We will ask you to confirm the licensing of your contribution.