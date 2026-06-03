# Security Policy

## Supported versions

`adjacency-agents` is on the `0.1.x` line. Security fixes target the
latest released version on PyPI.

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a vulnerability

Please report security issues privately rather than opening a public
issue. Use GitHub's [private vulnerability reporting][gh-report] for this
repository, or email **lincoln.sdatawise@gmail.com**.

[gh-report]: https://github.com/SDWLincoln/adjacency-agents/security/advisories/new

We aim to acknowledge reports within a few business days and will
coordinate a fix and disclosure timeline with you.

## Security model

The detailed threat model, trust boundaries, and the invariants enforced
in code live in [`docs/security.md`](docs/security.md). In short: the LLM
is treated as **untrusted** input and the application is **trusted**. The
library does **not** defend against malicious tool code or a compromised
application backend.
