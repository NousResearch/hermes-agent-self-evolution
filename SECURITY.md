# Security Policy

This document describes the security posture of **Mad Hermes Self-Evolution**,
an independent, MIT-licensed Rust port of
`NousResearch/hermes-agent-self-evolution` maintained by Madronis. It names the
security boundary the project relies on, defines scope for vulnerability
reports, describes the project's controls and CI gates, and gives the offline
commands for verifying release artifacts. Read Sections 2 and 3 before
submitting a report.

## 1. Supported Versions and Reporting a Vulnerability

### Supported versions

- The `main` branch.
- Future signed `v*` SemVer releases.

No signed `v0.1.0` tag has been published yet, and no published binary release
or registry package exists. Security fixes are intended to ship as patch
releases once versioned releases are published.

### Reporting a vulnerability

Report vulnerabilities privately through GitHub Security Advisories:

<https://github.com/madronis/mad-hermes-agent-self-evolution/security/advisories/new>

Do not open public issues for security vulnerabilities. The project does not
operate a bug bounty program.

A useful report includes:

- A concise description and severity assessment.
- The affected crate, file, and line range (for example
  `crates/hermes-evolve-http/src/lib.rs:120-145`).
- Environment details: the `evolve --version` output, the commit SHA or
  release tag, the target triple, and how the binary was obtained (release
  archive, local build, or container image).
- Reproduction steps against `main` or a release tag.
- A statement of which security boundary in Section 2 is crossed.

Reports about behavior that is explicitly out of scope under Section 3 are
still welcome as regular issues or pull requests, just not through the private
GitHub Security Advisory channel.

## 2. Security Posture and Trust Boundaries

### 2.1 Workspace and runtime

Mad Hermes Self-Evolution is a 21-crate, acyclic, Edition 2024 pure-Rust
workspace: the root `hermes-evolve` binary package (`evolve`) plus 20 library
crates. The toolchain is pinned to Rust `1.101.0` by `rust-toolchain.toml`, and
`#![forbid(unsafe_code)]` is enforced across all 21 workspace crates. Workspace
lints enable `clippy::pedantic` and guard `unwrap_used` and `expect_used`, with
warnings denied in CI.

The compiled binary contains zero runtime Python. The repository tracks zero
`.py` files, and the CLI runs zero subprocesses: `--run-tests` and `--test-cmd`
are recognized for compatibility but always refused, including during dry runs.
The standalone `hermes-evolve-code` crate is not linked into `evolve`; its
opt-in, test-only `cpython-reference` feature runs differential checks against
`python3` and is disabled by default.

The checked-in `Containerfile` is a digest-pinned two-stage build that compiles
with `rust:1.100-slim` and copies the verified `evolve` ELF binary into
digest-pinned `gcr.io/distroless/cc-debian12:nonroot`. The runtime image runs as
non-root UID/GID `65532:65532` and contains no Python or shell artifacts. The
image builds locally from `Containerfile` and is not published to a registry
yet.

### 2.2 Filesystem and input boundary

File operations refuse symlink and reparse-point components and enforce hard
byte caps (`util::read_bounded`). Output artifacts use checked temporary files,
atomic staging, and rename inside verified parent directories. SHA-256 digests
bind 31 frozen fixtures in `assets/MANIFEST.sha256`, campaign contracts, grader
controls, attempt ledgers, response evidence, and holdout replay evidence.

### 2.3 Network and credential boundary

The guarded OpenAI-compatible HTTP client uses TLS (`rustls` with `ring`) and
is DNS-pinned. Endpoint policy defaults to loopback and private LAN endpoints;
public remote endpoints require explicit `--allow-remote-endpoint`, HTTPS, and
public-address filtering that rejects loopback, private, link-local, shared,
documentation, and reserved ranges. Link-local and cloud metadata endpoints are
refused unconditionally, and proxies and redirects are disabled. The private
host allowlist permits only RFC 1918 and IPv6 unique-local addresses; loopback,
link-local, and metadata endpoints stay refused.

Credential-shaped command-line flags and ambient host, cloud, or CI credential
variables are rejected. Credential files must be regular files with owner-only
`0400` or `0600` permissions. Secrets are held in zeroizing scopes and are
never printed or persisted. Callers share explicit call-count and wall-clock
budgets; exhausting a configured budget fails closed.

### 2.4 Session-data consent boundary

Building datasets from local session history requires explicit consent through
`--consent-sessions` or its alias `--allow-session-data`. Consented import can
write sensitive artifacts locally. Secret filtering is not anonymization:
private trajectories, raw session data, and credentials must not be published.

### 2.5 The boundary: OS-level isolation

**The only security boundary against untrusted model inputs and outputs is
OS-level isolation of the process running the workflow** - a container
runtime, VM, or sandboxing supervisor. Nothing inside the compiled binary is
containment against a compromised model or host. `evolve` treats model
responses and input files as data, executes no model output as shell commands
or code, and starts zero subprocesses. Operators who ingest content they do not
control should run `evolve` under whole-process isolation; the shipped
digest-pinned, non-root `Containerfile` is provided for that posture.

No independent third-party security audit has been completed. Compiler lints,
tests, verification instruments, and CI gates are reviewable evidence, not
proof that vulnerabilities are absent.

## 3. Scope

### 3.1 In scope

- **Filesystem-boundary escape:** bypassing symlink or reparse-point refusal,
  hard byte caps, or atomic staging and rename in verified parent directories.
- **Network and SSRF policy bypass:** defeating DNS pinning, redirect or proxy
  refusal, loopback/private/link-local/metadata rejection, the private-host
  allowlist, or the explicit remote-endpoint requirement.
- **Credential exposure:** printing or persisting secrets, accepting
  credential-shaped flags or ambient CI variables, bypassing `0400`/`0600`
  key-file enforcement, or leaking credentials through errors or artifacts.
- **Consent-boundary bypass:** importing local session history without explicit
  `--consent-sessions` or `--allow-session-data` consent.
- **Integrity bypass:** defeating digest-pinned fixture, manifest, contract,
  ledger, response-evidence, or holdout-replay verification.
- **Subprocess or code-execution bypass:** causing `evolve` to execute
  subprocesses, test commands, or imported Python source despite the documented
  refusals.
- **Release and supply-chain integrity:** defects in workflow tag binding,
  artifact verification, action pinning, permission boundaries, or release
  artifact construction.
- **Container isolation defects:** privilege, runtime-content, or base-image
  pinning defects in `Containerfile`.

### 3.2 Out of scope

"Out of scope" means "not a security vulnerability under this policy," not
"not worth reporting." Improvements and hardening ideas are welcome as regular
issues or pull requests.

- **Prompt injection per se.** Producing unusual model output is not itself a
  vulnerability without a chained Section 3.1 outcome.
- **Consequences of a chosen isolation posture.** Running untrusted inputs
  without OS-level isolation, or relying on in-process checks as containment,
  is outside the supported security posture.
- **Operator-published sensitive data.** Publishing raw session data,
  trajectories, or credentials after consenting to session import is the
  operator's choice. Secret filtering is not anonymization.
- **Configured budgets.** Resource consumption within explicitly configured
  call-count or wall-clock budgets is expected behavior.
- **Independent forks and modifications.** Issues introduced by downstream
  patches or third-party packaging are outside the scope of this repository.

## 4. CI and Supply-Chain Gates

The repository configures the following fail-closed gates:

- **Tests and quality (`.github/workflows/tests.yml`):** `cargo fmt --all
  --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`,
  the workspace test suite on Linux and Windows, macOS tests, documentation
  checks, shell-script syntax checks, generated-stats and architecture checks,
  a release binary build, and opt-in `cpython-reference` parity tests.
- **Security gates:** `tests.yml` runs `cargo audit` and `cargo deny check`
  (advisory and yanked-crate checks, license allowlist, and crate bans) and a
  digest-pinned `gitleaks` scan of the working tree and commit history.
  `.github/workflows/codeql.yml` runs CodeQL analysis, `.github/workflows/scorecard.yml`
  runs OpenSSF Scorecard, and `.github/workflows/zizmor.yml` runs `zizmor`
  workflow security analysis.
- **Workflow hardening:** actions are pinned to commit SHAs, `actions/checkout`
  sets `persist-credentials: false`, and workflows use read-only job permissions
  unless a step explicitly requires more.

`.github/workflows/release.yml` is configured for four targets:
`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`,
`aarch64-apple-darwin`, and `x86_64-pc-windows-msvc`. It declares top-level
`permissions: {}`, assigns least-privilege permissions per job, and requires no
secrets: signing uses keyless Sigstore OIDC and `github.token` only.
`workflow_dispatch` is a strict non-publishing dry-run that builds archives,
CycloneDX SBOMs, and checksums without signing, minting attestations, or
creating a GitHub Release. A pushed `v*.*.*` tag validates fail-closed that
`GITHUB_REF` is `refs/tags/<tag>`, that the tag is strict SemVer 2.0.0
`vMAJOR.MINOR.PATCH` with an optional prerelease suffix and no `+` build
metadata, that its major version is not calendar-style (`>= 2000`), that the
tag resolves to `GITHUB_SHA`, and that the tag matches the Cargo workspace
version. Tag-push runs for the same ref serialize through a concurrency group,
while manual dry-runs remain independent by run ID. The workflow builds the
four targets, publishes keyless Cosign `.bundle` signatures and SLSA
build-provenance attestations, and re-verifies all 13 primary artifacts in a
separate job. In the publish job, it fails closed unless the remote tag still
resolves to `GITHUB_SHA` and no release or draft for that tag exists (only an
explicit HTTP 404 is treated as absent). It then creates a draft GitHub Release
with the 26 verified assets (13 primary artifacts plus 13 `.bundle` files),
resolves that draft's numeric release ID, reads it back to verify the exact
asset set, sizes, uploaded state, and `sha256:` digests (leaving the draft
unpublished on failure), re-checks the remote tag binding, and publishes only
that exact release ID.

## 5. Release Artifact Verification

Each published release is built from a tagged commit, signed keyless with
Sigstore (workflow OIDC identity), covered by SLSA build-provenance
attestations, and checksummed. Verify every download before extracting or
running it.

Each release carries, per target:

| File | Purpose |
|---|---|
| `evolve-X.Y.Z-<target>.tar.gz` or `.zip` | release archive: the `evolve` binary (`evolve.exe` on Windows), `LICENSE`, `NOTICE`, `README.md`, `SECURITY.md`, and `UPSTREAM_ATTRIBUTION.md` |
| `sbom-<target>.cdx.json` | deterministic CycloneDX 1.5 SBOM derived from per-target `cargo metadata` |
| `SHA256SUMS-<target>` | SHA-256 checksums for that target's archive and SBOM |
| `*.bundle` | keyless Sigstore bundle (signature, certificate, and transparency-log entry) for each primary artifact |
| `SHA256SUMS` | aggregate SHA-256 checksums for the 13 primary artifacts |

The supported targets are `x86_64-unknown-linux-gnu`,
`aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, and
`x86_64-pc-windows-msvc`. The 13 primary artifacts are four archives, four
SBOMs, four per-target checksum files, and the aggregate `SHA256SUMS`. Signature
bundles and attestations exist only for real `v*.*.*` tag pushes; dry-run
artifacts are unsigned and unpublished.

Run the commands below from the directory holding the downloaded files.
Replace `X.Y.Z` with the release version, and substitute the target you
downloaded. Prerequisites: `sha256sum`, `cosign`, `gh` (authenticated against
the repository), and `jq` on the host, plus a local git checkout of the
release tag for the commit lookup.

```bash
# 1. Offline checksum verification (per-target and aggregate)
sha256sum -c SHA256SUMS-x86_64-unknown-linux-gnu
sha256sum -c SHA256SUMS

# 2. Keyless Sigstore signature verification
cosign verify-blob \
  --bundle evolve-X.Y.Z-x86_64-unknown-linux-gnu.tar.gz.bundle \
  --certificate-identity "https://github.com/madronis/mad-hermes-agent-self-evolution/.github/workflows/release.yml@refs/tags/vX.Y.Z" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  evolve-X.Y.Z-x86_64-unknown-linux-gnu.tar.gz

# 3. SLSA build-provenance verification
TAG=vX.Y.Z
TAG_COMMIT="$(git rev-parse "${TAG}^{commit}")"
gh attestation verify evolve-X.Y.Z-x86_64-unknown-linux-gnu.tar.gz \
  --repo madronis/mad-hermes-agent-self-evolution \
  --signer-workflow madronis/mad-hermes-agent-self-evolution/.github/workflows/release.yml \
  --source-ref "refs/tags/${TAG}" \
  --source-digest "${TAG_COMMIT}"

# 4. SBOM inspection
jq -r '.components[].purl' sbom-x86_64-unknown-linux-gnu.cdx.json | sort
```

Notes:

- Every archive, SBOM, per-target checksum file, and the aggregate `SHA256SUMS`
  is individually signed and attested on tag pushes; repeat steps 2 and 3 for
  each file you rely on.
- The certificate identity embeds the tag ref. Tag pushes execute from
  `refs/tags/<tag>`, so the `...@refs/tags/vX.Y.Z` identity, the
  `--source-ref refs/tags/<tag>` argument, and the `--source-digest <commit>`
  argument all match the release workflow's identities.
- The SBOM is deterministic CycloneDX 1.5 JSON containing
  `metadata.component` for `hermes-evolve` and `components` entries with
  package URLs of the form `pkg:cargo/<name>@<version>` and license metadata
  where declared by the crate.

## 6. Disclosure

Vulnerability reports and fixes are coordinated through the private GitHub
Security Advisory thread. Reporters are credited in release notes unless they
request anonymity.
