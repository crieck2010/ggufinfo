# Security Policy

## Supported Versions
| Version | Supported |
| :--- | :--- |
| 0.1.x | Yes |

## Security Model
`ggufinfo` parses untrusted binary headers and optionally fetches byte ranges from remote HTTP(S) URLs. It enforces safety bounds on string lengths, metadata key counts, tensor ranks, tensor counts, and array materialization to prevent excessive memory allocation from malformed headers.

When `HF_TOKEN` is set in the environment, it is sent as a bearer token only to `huggingface.co` hosts (including redirects).

## Reporting a Vulnerability
Please report security issues privately through the repository Security Advisory page on GitHub (`https://github.com/crieck2010/ggufinfo/security/advisories`) rather than opening a public issue.
