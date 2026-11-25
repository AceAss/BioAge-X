# Security policy

## Supported versions

Only the latest 2.0.x release receives security fixes. Version 1.0 had a different web stack and is no longer maintained.

## Reporting a vulnerability

Please report privately and do not open a public issue for something that is not yet fixed. Use GitHub's private vulnerability
reporting on this repository (Security tab, then "Report a vulnerability"). If that is not available, open an issue that says only
that you have a security report and asks for a private way to send it; do not put details in it.

Helpful reports say what you did, what you expected, what happened, the version (`bioage --version`) and whether it needs a
browser, a crafted file or network access to the port.

## What is in scope

The web app and its API, the report generator, the dataset downloader and the file importers. Examples: bypassing the Host or
Origin checks, reading or writing outside the data and runs folders, script injection through a dataset name, a feature name or an
uploaded file, a download that escapes the host allow-list, loading a model file that this installation did not write.

## What the web app does and does not protect

The app is meant to run on your own computer and has **no accounts or login**. It defends against what a web page open in your
browser could make the app do (DNS rebinding, cross-site requests, injected markup), not against a person who can reach the port.
The full list of measures and limits is in [docs/API.md](docs/API.md#security).

* `bioage serve` listens on the loopback address and refuses another one unless you pass `--allow-remote`. If you do, put your own
  authentication and TLS in front of it.
* A model bundle is a Python pickle. The app and `bioage predict` verify its recorded SHA-256 before loading it and the API has no
  route to upload one, but a checksum cannot make an untrusted bundle safe. Only use runs that you created yourself.
* Uploaded datasets are parsed as CSV with size limits; they are never executed.

## Out of scope

Running the app exposed to the internet without your own authentication; loading a run folder or a model file that someone else
gave you; weaknesses in optional third-party packages (report those to their maintainers).
